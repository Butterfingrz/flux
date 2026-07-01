# 三个文件的角色与关系总览

## 总览

这是一个 **生产者-消费者（Producer-Consumer）** 的 tile 级流水线融合设计，用于 Ulysses 风格的序列并行中的 pre-attention QKV projection + All-to-All transpose。三个文件的角色分别是：

| 文件 | 角色 | 运行位置 |
|------|------|---------|
| `gemm_v3_pre_attn_a2a_transpose_kernel.hpp` | **Producer** — GEMM 计算 + tile 级 barrier 信号发布 | compute stream 上的 CUTLASS kernel |
| `pre_attn_qkv_pack_a2a_impls.cu` | **Consumer** — 轮询 barrier → P2P 拉取 → transpose + Q/K/V unpack | comm_stream 上的自定义 kernel |
| `gemm_all2all_transpose.cc` | **Host 编排器** — 对称 buffer 分配、barrier 管理、双 stream 调度 | CPU 侧 PyTorch C++ extension |

它们的数据流和控制流可以这样概括：

```
Host (gemm_all2all_transpose.cc)
  │
  ├─ 1. 分配对称 buffer（GEMM output / barrier / sync）
  ├─ 2. 重置 barrier → sp_group_barrier_all()
  ├─ 3. 在 compute_stream 上启动 GEMM（Producer）
  ├─ 4. comm_stream 等 ready_event → 启动通信 kernel（Consumer）
  └─ 5. compute_stream 等 comm_event → 返回结果

      compute_stream                 comm_stream
      ─────────────                 ────────────
      GEMM tile [0,0] 完成           (等待 ready_event)
        │ epilogue: arrive(barrier)    │
      GEMM tile [0,1] 完成           poll barrier[0,0] → ready!
        │ epilogue: arrive(barrier)    │ pull tile from peer → transpose
      GEMM tile [1,0] 完成           poll barrier[0,1] → ready!
        │ ...                          │ pull tile from peer → transpose
                                       │ ...
```

---

## 一、Host 编排器：`gemm_all2all_transpose.cc`

### 1.1 构造时的对称 buffer 分配

构造函数 (`GemmAllToAllTransposeOpImpl`, line 253) 做了三件关键的事：

**a) GEMM 输出对称 buffer** (`init_output_buffer`, line 146):
```
flux_create_tensor_list({max_num_comm_buf, gemm_m, gemm_n}, ...)
```
通过 IPC/NVSHMEM 在所有 local rank 上分配对称显存。每个 rank 都能通过 NVLink P2P 直接访问其他 rank 的 buffer。`gemm_output_ptrs_[i]` 存的就是 SP group 中第 i 个 peer 的 buffer 地址（line 159-162）。

**b) Barrier 对称 buffer** (`init_barrier_buffer`, line 194):
大小按最小 tile 粒度（32×32）预分配 worst-case：
```cpp
int32_t num_tile_m = (gemm_m + 32 - 1) / 32;
int32_t num_tile_n = (gemm_n + 32 - 1) / 32;
int64_t max_barrier_workspace_size = num_tile_m * num_tile_n * sizeof(int32_t);
```
同样通过 IPC 对称分配，`barrier_ptrs_[i]` 指向 rank i 的 barrier buffer。

**c) Group sync buffer** (`init_group_sync_buffer`, line 209): 用于 SP group 内的 barrier 同步。

### 1.2 `forward_impl` — 核心编排流程 (line 488)

这是最关键的 host 侧编排函数，完整流程如下：

**Step 1: Meta + HParams 解析** (line 531-545)
```cpp
auto meta = get_gemm_meta(this->comm_op_, ...);       // 决定"这是什么算子"
auto rt_config = get_rt_config(sp_size, nnodes, m, n, k);
UnifiedGemmHParams hparams = OpRegistry::instance().get_hparams(meta, rt_config);
auto cutlass_op = OpRegistry::instance().get_op(meta, hparams);  // 拿到具体 CUTLASS kernel
auto [tile_m, tile_n, _] = hparams.tile_shape();  // 提取 tile 形状 — 这个值同时决定 barrier 粒度
```

`meta.comm_op` 区分两种模式：`_PreAttnAllToAllTranspose`（单输出 tensor，线性 head 映射）和 `_PreAttnQKVPackAllToAll`（Q/K/V 三路拆包 + GQA head 映射）。

**Step 2: 组装 GEMM 参数** (line 552-566)
```cpp
gemm_args = GemmAllToAllTransposeArguments{
    .gemm_output = this->gemm_output_buffer_.data_ptr(),  // 写入本地对称 buffer
    .barrier_ptrs = this->barrier_ptrs_.data(),            // 所有 rank 的 barrier 指针
    .sm_margin = sm_margin + num_comm_sm};                 // 为通信 kernel 预留 SM
```

关键点：`sm_margin` 把通信所需的 SM 数量从 GEMM 的可用 SM 中扣除，使 GEMM 只占用 `total_SM - num_comm_sm` 个 SM，留出硬件资源给通信 kernel 并发执行。

**Step 3: Barrier 重置 + Group 同步** (line 604-608)
```cpp
this->reset_barrier(stream);       // cudaMemsetAsync 清零 barrier buffer
sp_group_barrier_all(stream);      // 确保所有 rank 都完成清零后才启动通信 kernel
```
这是 **pull 模式** 的要求：通信 kernel 去读远端 rank 的 barrier，必须保证远端 barrier 已经被清零，否则会读到上一轮遗留的 stale flag。

**Step 4: 启动 GEMM（Producer）** (line 613-616)
```cpp
CUDA_CHECK(cudaEventRecord(this->ready_event_, stream));
cutlass_op->run(gemm_args, workspace, stream);  // 在 compute stream 上启动
```
`ready_event_` 是为了让 comm_stream 知道"GEMM 至少已经被 launch 了"。

**Step 5: 启动通信 kernel（Consumer）** (line 618-626)
```cpp
CUDA_CHECK(cudaStreamWaitEvent(this->comm_stream_, this->ready_event_));
// 如果 CUDA_DEVICE_MAX_CONNECTIONS != 1，还会用 CUStreamWaitValue 等第一个 barrier flag
if (get_int_from_env("CUDA_DEVICE_MAX_CONNECTIONS", -1) != 1) {
    CU_CHECK(CUStreamWaitValue(this->comm_stream_,
        (CUdeviceptr)(this->barrier_buffer_.data_ptr()), 1, CU_STREAM_WAIT_VALUE_EQ));
}
```
这里的 `CUStreamWaitValue` 是一个硬件级别的内存轮询等待——comm_stream 上的 SM 执行到这里时会自旋，直到 `barrier_buffer_[0] == 1`。这样通信 kernel 不会在 GEMM 还没产出任何 tile 时就白白占用 SM 空转。

然后根据 `comm_op_` 分发到不同的通信 kernel (line 631-657)：
```cpp
if (comm_op_ == A2ATranspose) {
    a2a_transpose_impl(..., tile_m, tile_n, ...);  // 把 tile_m/tile_n 传给通信侧
} else if (comm_op_ == QKVPackA2A) {
    qkv_pack_a2a_impl(..., tile_m, tile_n, ...);   // 同样传 tile_m/tile_n
}
```

**最关键的设计点**：`tile_m` / `tile_n` 被原样传给通信 kernel 作为 `m_per_barrier` / `n_per_barrier`。这定义了 **GEMM tile 网格和 barrier 网格之间的一一映射关系** —— 生产者按 `(tile_m, tile_n)` 写 ready flag，消费者按同样的 `(m_per_barrier, n_per_barrier)` 去查 ready flag。

**Step 6: 双 stream 同步** (line 658-659)
```cpp
CUDA_CHECK(cudaEventRecord(this->comm_event_, this->comm_stream_));
CUDA_CHECK(cudaStreamWaitEvent(stream, this->comm_event_));
```
让 compute stream 等通信完成后再返回。

---

## 二、Producer：`gemm_v3_pre_attn_a2a_transpose_kernel.hpp`

### 2.1 CUTLASS Kernel 构建

`GemmV3PreAttnAllToAllTranspose_Kernel` (line 39) 继承 `GemmV3BaseKernel`，只 override 了两个关键点：

**a) Epilogue Dispatch Policy** (line 64-69):
```cpp
using DispatchPolicy = Sm90TmaWarpSpecialized<
    /*StagesC=*/1, /*StagesD=*/1, FragmentSize, ReuseSmemC, DelayTmaStore>;
```
将 `StagesD` 强制设为 1。因为 `Sm90AuxSetReady::end()` 需要在 `tma_store_wait<0>()` 之后发布 barrier，如果有多个 D stage 流水线化，等待语义会变得不正确。

**b) EVT（Epilogue Visitor Tree）** (line 106-120):
```
CustomEVT = Sm90EVT<Sm90AuxSetReady, EVT_D>
```
最终的 epilogue 是一个两层树：
- 内层 `EVT_D`：正常的 `alpha * acc + beta * C` 计算和 D 的 TMA store
- 外层 `Sm90AuxSetReady`：在 TMA store 完成后，发布 tile-level ready flag

### 2.2 Device Wrapper — 参数注入

`GemmV3PreAttnAllToAllTranspose_Device` (line 160) 的核心是 `to_gemm_args_impl` (line 181)，它把运行时的 `GemmAllToAllTransposeArguments` 转成 CUTLASS 的 `Gemm::Arguments`。最关键的一行：

```cpp
epilogue.thread = {
    ...,
    {.barrier_ptr_aux = ptr_barriers[args.rank]}  // 只传本 rank 的 barrier 指针
};
```

这是 **pull 模式** 的关键：GEMM kernel 只往自己本地的 barrier buffer 写 ready flag，不涉及远端。通信 kernel 主动去读远端 rank 的 barrier。

### 2.3 Barrier 空间大小计算 (line 270-278)

```cpp
std::size_t nflags = ceil_div(args.m, tile_m) * ceil_div(args.n, tile_n);
```
一个 barrier flag 对应一个 GEMM CTA tile。Barrier 空间是一个 2D 网格，行数 = M 方向的 tile 数，列数 = N 方向的 tile 数。

---

## 三、`sm90_evt.hpp` — Sm90AuxSetReady 的实现

这是嵌入在 CUTLASS epilogue 中的副作用 op。核心在 `ConsumerStoreCallbacks::end()` (line 231):

```cpp
CUTLASS_DEVICE void end() {
    auto [m, n, _] = tile_coord_mnl;
    int tile_idx = tile_layout(m, n);      // (m,n) row-major flatten 成 1D index
    tma_store_wait<0>();                   // 等 TMA store 真正完成（数据已落到 global memory）
    Barrier::arrive_inc(params_ptr->barrier_ptr, thread_idx, tile_idx);  // 原子写 flag
}
```

`tile_layout` 在构造时建立（line 208-210）：
```cpp
int m_tiles = ceil_div(M, size<0>(TileShape{}));
int n_tiles = ceil_div(N, size<1>(TileShape{}));
tile_layout = make_layout(make_shape(m_tiles, n_tiles), make_stride(n_tiles, 1));
```
这是 row-major 的 2D→1D 映射：`tile_idx = m * n_tiles + n`。

**时序保证**：`tma_store_wait<0>()` 确保 TMA 异步 store 已经完成，数据确实在 global memory 中了，然后才通过 `arrive_inc` 原子操作发布 flag。通信 kernel 的 `ld_acquire` 语义保证它看到 flag=1 后，一定能看到 flag 所保护的数据。

---

## 四、Consumer：`pre_attn_qkv_pack_a2a_impls.cu`

### 4.1 通信 kernel 的 tiling 方案

通信 kernel 使用 **完全不同于 GEMM 的 tile 形状**（line 431-432 in `.cc`）：
```cpp
constexpr int32_t TILE_S = 256;   // 沿 seq 维度
constexpr int32_t TILE_NH = 4;    // 沿 nheads 维度
```

而 GEMM 的 tile 可能是 128×256 之类。但两者通过 **barrier 网格** 建立映射。

### 4.2 坐标变换：通信 tile → GEMM barrier 网格

`wait_ready` (line 90-149) 是整个 barrier 协议的消费侧核心。它做了三层坐标变换：

**第一层：通信 tile → Producer GEMM 的 M/N 坐标**
```cpp
// M 轴：local seq → remote rank 的 GEMM M 坐标
int32_t producer_m_begin = tile_info.bs_idx * local_seq_len_remote_rank
                         + tile_info.seq_begin - seq_len_offset_remote_rank;
// N 轴：local head index → GEMM 的 N 坐标（需要 GQA-aware 的 head 反算）
int32_t input_nh_begin = linear_out_nh_idx_to_input_nh_idx(
    tile_info.nh_begin, local_q_nheads, local_k_nheads, local_v_nheads, rank, world_size);
int32_t producer_n_begin = input_nh_begin * head_dim;
```

`linear_out_nh_idx_to_input_nh_idx` (line 72-88) 是 GQA 场景下的关键函数——它将输出侧的线性 head 索引（Q heads 排前面、K heads 排中间、V heads 排后面）反算回 GEMM 输出矩阵中的 N 轴位置。

**第二层：GEMM M/N 坐标 → Barrier 网格坐标**
```cpp
int32_t barrier_m_begin = producer_m_begin / m_per_barrier;  // m_per_barrier = GEMM tile_m
int32_t barrier_m_end = (producer_m_end - 1) / m_per_barrier;
int32_t barrier_n_begin = producer_n_begin / n_per_barrier;  // n_per_barrier = GEMM tile_n
int32_t barrier_n_end = (producer_n_end - 1) / n_per_barrier;
```

**第三层：轮询矩形区域内所有 flag**
```cpp
for (int32_t i = threadIdx.x; i < num_barriers; i += blockDim.x) {
    int32_t *flag_ptr = barrier_ptr + (m_idx + barrier_m_begin) * num_barriers_per_row
                       + n_idx + barrier_n_begin;
    while (ld_acquire(flag_ptr) != 1) { }  // 自旋等待
}
__syncthreads();  // 确保 block 内所有线程都看到了 ready
```

一个通信 tile 可能跨越多个 GEMM tile，所以需要等待一个 **矩形区域** 内的所有 barrier flag。

### 4.3 数据搬运 + Transpose + Q/K/V Unpack

`pull_tile_to_local` (line 152-233) 在 barrier ready 后，通过 NVLink P2P load 直接读取远端 rank 的 GEMM 输出 buffer，同时完成三件事：
1. **All-to-All 通信**：从 `input_ptrs[remote_rank]` 读取远端数据
2. **Head transpose**：GEMM 输出是 `[bs, local_seq, nheads_total * head_dim]`，通信 kernel 写入 `[bs, global_seq, local_nheads, head_dim]`
3. **Q/K/V 拆包**：根据 head index 分别写入 `q_ptr` / `k_ptr` / `v_ptr`

```cpp
vec_output_ptr = is_q_head ? vec_q_ptr : (is_k_head ? vec_k_ptr : vec_v_ptr);
vec_output_ptr[out_offset] = vec_input_ptr[input_offset];  // 单条指令完成 pull + transpose
```

### 4.4 CTA 调度

kernel launch 用 `num_comm_sm` 个 block (line 326)。分配策略根据 `num_comm_sm >= world_size` 还是 `< world_size` 分两条路径：
- **充足 SM**：每个 remote rank 分配 `num_comm_sm / world_size` 个 block，各 block 按 stride 遍历该 rank 的 tile
- **SM 不足**：每个 block 轮流处理多个 remote rank 的 tile

---

## 五、三者之间的 "ABI 契约"

三个文件通过以下共享约定耦合：

1. **Barrier 网格** 由 `hparams.tile_shape()` 定义，Host 从 hparams 中提取 `tile_m` / `tile_n`，同时传给 Producer（通过 CUTLASS TileShape 模板参数）和 Consumer（通过 `m_per_barrier` / `n_per_barrier` 运行时参数）。

2. **对称 buffer** 由 Host 分配，Producer 写入自己本地的 `gemm_output_buffer_`，Consumer 通过 `input_ptrs[remote_rank]` 读取远端。所有 rank 上 buffer 的 shape 和 layout 必须一致。

3. **Barrier 指针** 在 pull 模式下：Producer 只写本地 `barrier_ptrs[rank]`，Consumer 读远端 `barrier_ptrs[remote_rank]`。

4. **Barrier flag 的 2D→1D 映射** 两侧必须一致：`tile_idx = m_tile * n_tiles + n_tile`，其中 `n_tiles = ceil_div(N, tile_n)`。

```
Producer (GEMM epilogue)              Consumer (Comm kernel)
───────────────────────              ────────────────────────
tile_layout(m, n) = m*n_tiles+n  ←→  barrier_ptr + m*num_barriers_per_row + n
tma_store_wait<0>()                  ld_acquire(flag_ptr) != 1 → spin
arrive_inc(barrier_ptr, tile_idx)    while ld_acquire(...) → ready → pull data
```

这就是为什么文档中说 `GemmHParamsT::tile_shape` 实际上定义了"生产者 GEMM tile 网格"和"消费者 wait_ready barrier 网格"的 **共同 ABI**。
