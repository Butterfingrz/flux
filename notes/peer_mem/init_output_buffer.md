## `init_output_buffer()` 深入分析

### 核心职责：为 Pull 模式通信搭建"对称显存 + 指针表"基础设施

`init_output_buffer()`（第 145-190 行）做三件事：

1. **分配跨 GPU 可访问的对称 GEMM 输出 buffer**
2. **从中提取本 SP group 内各 peer 的原始指针**
3. **将指针数组拷贝到 GPU 显存，供通信 kernel 使用**

---

### 第一步：对称 buffer 分配（第 151-153 行）

```cpp
this->gemm_output_buffers_ = flux_create_tensor_list(
    {this->max_num_comm_buf_, gemm_m, gemm_n}, this->output_dtype_, this->pg_world_.get());
this->gemm_output_buffer_ = this->gemm_output_buffers_[this->local_rank_];
```

`flux_create_tensor_list()` 是整个 pull 模式的基石。它在 `flux_shm.cc:434` 中实现，有两条路径：

**NVSHMEM 路径**（`flux_shm.cc:95-147`，≤8 GPU 时优先）：
- 每个 rank 调用 `nvshmem_malloc(size)` 分配一块显存
- 对本 rank：返回的 tensor 直接包裹这块指针，且注册了 `nvshmem_free` 析构器
- 对其他 rank：调用 `nvshmem_ptr(ptr, rank_global)` 获取对方显存在本 GPU 地址空间中的映射地址，用 `at::from_blob(rptr, shape)` 包装——**无析构器，因为内存归对方管**

```cpp
// flux_shm.cc:119-143 核心逻辑
for (int i = 0; i < local_world_size; i++) {
    int rank_global = i + rank_offset;
    if (rank == rank_global) {
        // 自己的 buffer：拥有所有权
        tensors.emplace_back(at::from_blob(ptr, shape, nvshmem_free_deleter, option_gpu));
    } else {
        // peer 的 buffer：只是一个可直接解引用的远端地址映射
        void *rptr = nvshmem_ptr(ptr, rank_global);
        tensors.emplace_back(at::from_blob(rptr, shape, option_gpu));
    }
}
```

**关键语义**：返回的 `vector<Tensor>` 按 local_rank 索引。`tensors[i]` 虽然是本地可访问的 tensor 对象，但其底层指针实际指向 GPU `i` 的显存。GPU kernel 可以直接通过 NVLink 解引用这些指针来读写远端数据。

buffer 的 shape 是 `[max_num_comm_buf, gemm_m, gemm_n]`：
- `gemm_m = bs * (seq / sp_size)` — 本地序列维度
- `gemm_n = n_dim` — 全部 head 维度（`nheads * head_dim`）
- `max_num_comm_buf` — 支持多 buffer 流水线（no_cpy API 场景）

每个 rank 的 GEMM kernel 只往自己的 `gemm_output_buffer_`（即 `gemm_output_buffers_[local_rank_]`）中写入结果。

---

### 第二步：提取 SP group 内 peer 指针（第 155-161 行）

```cpp
int32_t sp_group_offset = this->local_rank_ / this->sp_size_ * this->sp_size_;
for (int32_t i = 0; i < this->sp_size_; ++i) {
    this->gemm_output_ptrs_[i] = this->gemm_output_buffers_[i + sp_group_offset].data_ptr();
}
```

这里有一个重要的**SP group 子集**概念：
- `local_world_size` 个 GPU 可能分成多个 SP group（例如 8 GPU、sp_size=4 时有 2 个 SP group）
- `sp_group_offset` 计算当前 rank 所在 SP group 的起始 local_rank
- 只提取**同一 SP group** 内 peer 的指针，因为 all-to-all transpose 只在 SP group 内进行

`gemm_output_ptrs_[i]` 存的是 SP group 中第 `i` 个 peer 的 GEMM 输出 buffer 的起始地址。这些地址对本 GPU 是**直接可解引用的**（NVLink P2P 或 NVSHMEM 地址映射）。

---

### 第三步：指针数组拷贝到 GPU（第 163-171 行）

```cpp
const int ptrs_buffer_bytes = sizeof(void *) * (this->sp_size_);
this->gemm_output_ptrs_buffer_ = torch::empty(
    {ptrs_buffer_bytes}, at::TensorOptions(at::kCUDA).dtype(at::ScalarType::Byte));
CUDA_CHECK(cudaMemcpy(
    this->gemm_output_ptrs_buffer_.data_ptr(),
    this->gemm_output_ptrs_.data(),
    ptrs_buffer_bytes,
    cudaMemcpyHostToDevice));
```

为什么需要这一步？因为 `gemm_output_ptrs_` 是 host 端的 `std::vector<void*>`，GPU kernel 无法访问 host 内存。所以把这个指针数组拷到一个 CUDA tensor 上。通信 kernel 的参数 `input_ptrs` 就指向这个 tensor：

```cpp
// a2a_transpose_impl() 第 360 行
PreAttnAll2AllTransposeParam param = {
    .input_ptrs = (void **)input_ptrs.data_ptr(),  // ← 就是 gemm_output_ptrs_buffer_
    ...
};
```

通信 kernel 内部使用方式（`pre_attn_a2a_transpose_impls.cu`）：

```cpp
// 通信 kernel 中直接通过 NVLink 从 remote_rank 的 GEMM 输出中读取数据
ElementVec *vec_input_ptr = (ElementVec *)param.input_ptrs[remote_rank];
vec_output_ptr[out_offset] = vec_input_ptr[input_offset];  // P2P read via NVLink
```

---

### 第四步：多 buffer 指针表（第 174-189 行）

```cpp
for (int32_t i = 0; i < this->max_num_comm_buf_; ++i) {
    torch::Tensor comm_buf_pts = torch::empty({ptrs_buffer_bytes}, ...);
    std::vector<void *> comm_buf_ptrs(this->sp_size_, nullptr);
    for (int32_t j = 0; j < this->sp_size_; ++j) {
        auto comm_buf = this->gemm_output_buffers_[j + sp_group_offset].slice(0, i, i + 1);
        comm_buf_ptrs[j] = comm_buf.data_ptr();
    }
    CUDA_CHECK(cudaMemcpy(comm_buf_pts.data_ptr(), comm_buf_ptrs.data(), ...));
    comm_buf_ptrs_buffer_list_.push_back(comm_buf_pts);
}
```

这是为 **no_cpy API** (`qkv_pack_a2a` / `pre_attn_a2a`) 准备的。buffer shape 的第一维是 `max_num_comm_buf`，相当于多个独立的通信 buffer "槽位"。`comm_buf_ptrs_buffer_list_[i]` 里存的指针数组，每个指针指向各 peer 的第 `i` 个 buffer 槽位的起始地址。

这使得用户可以预先把数据写入某个 comm_buf 槽位（通过 `get_input_comm_buf()`），然后调用 `pre_attn_qkv_pack_a2a_no_cpy()` 直接在那个槽位上做 all-to-all，省去一次额外的 D2D 拷贝。

---

### Pull 模式完整数据流

将 `init_output_buffer()` 放到完整的 forward 流程中：

```
初始化阶段 (init_output_buffer):
  ┌─────────────────────────────────────────────────────────┐
  │  GPU 0 (SP rank 0)     GPU 1 (SP rank 1)               │
  │  ┌─────────────────┐   ┌─────────────────┐             │
  │  │ gemm_output_buf │   │ gemm_output_buf │  ← 对称分配 │
  │  │  (NVSHMEM/IPC)  │   │  (NVSHMEM/IPC)  │             │
  │  └────────┬────────┘   └────────┬────────┘             │
  │           │                     │                       │
  │  GPU 0 持有指针表:              GPU 1 持有指针表:        │
  │  ptrs[0] → GPU0.buf            ptrs[0] → GPU0.buf      │
  │  ptrs[1] → GPU1.buf            ptrs[1] → GPU1.buf      │
  │   (NVLink 映射地址)              (NVLink 映射地址)       │
  └─────────────────────────────────────────────────────────┘

运行阶段 (forward_impl):
  gemm_stream:
    GEMM kernel 写入本地 gemm_output_buf
    每个 tile 写完 → tma_store_wait<0>() → barrier_arrive(flag=1)

  comm_stream:
    通信 kernel 启动，每个 block 负责一个 remote_rank
    ├── wait_ready(): 轮询 remote_rank 的 barrier_ptrs[remote_rank]
    │   直到目标 tile 的 flag == 1
    ├── 直接解引用 input_ptrs[remote_rank] 从远端 GPU 读数据 (NVLink P2P)
    └── 边读边转置，写入本地 output (SP→TP 布局变换)
```

**为什么是 Pull 而非 Push？**
- Push 模式下 producer 需要知道 consumer 的输出布局才能正确写入，耦合度高
- Pull 模式下 GEMM kernel 只管写自己的对称 buffer，不关心谁来读、怎么转置
- 通信 kernel 掌握全部布局映射逻辑（SP 切分→TP 切分的坐标变换），独立做转置
- GEMM epilogue 只需增加一个极轻量的 `Sm90AuxSetReady::end()` 副作用（设 barrier flag），不影响 GEMM 性能
