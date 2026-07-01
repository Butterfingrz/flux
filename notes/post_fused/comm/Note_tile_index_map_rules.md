# 关于 Ulysses Fused 中 “Host 端预计算静态映射表” 的入口、数据结构与调用链分析

本文基于以下已有分析继续向前追踪，并重点回答：

- 在 Ulysses fused 路径里，是否真的存在一张由 Host 端根据 `problem shape` 预计算出的“静态映射表”？
- 如果有，它的入口、数据结构、调用链在哪里？
- 如果没有，那么 Host 端到底提前准备了什么，device 端又在哪里完成真正的映射？

关联文档：

- `dev_md/ulysses_fused/comm/get_tile_info.md`
- `dev_md/ulysses_fused/comm/push_tile_to_dst.md`
- `dev_md/ulysses_fused/comm/note_how_to_ues_comm_kernel.md`
- `dev_md/ulysses_fused/comm/note_pre_compute_coord.md`

---

## 1. 先给结论

### 1.1 对 post-attn `all_to_all_transpose + gemm` 这条路径

严格说，**不存在一张由 Host 端显式展开出来的 `src -> dst` 元素级静态映射表**。

Host 端真正提前固定的，是一套**静态坐标规则**：

- 对称通信缓冲区的布局
- peer buffer 的基址指针表
- barrier buffer 的槽位规则
- 通信 tile 的 chunk 粒度
- GEMM 消费侧等待 barrier 的 chunk 规则

真正的分布式转置地址映射，是在 device 侧由：

- `get_tile_info()`
- `push_tile_to_dst()`

这两个函数按闭式公式即时计算出来的。

换句话说：

> Host 端没有生成一张“查表式 mapping table”，而是把 shape 变成了一套可复用的静态规则和指针数组；kernel 再基于这些规则实时解出 tile 的全局坐标和目标地址。

### 1.2 对 pre-attn `qkv-proj + all_to_all` 这条路径

这条路径**更接近**“Host 端先定一张静态表”，但这张“表”也不是元素级地址表，而是：

- 一个由 GEMM tile shape 决定的 **barrier tile-grid**
- 一个由 `cusum_seq_lens` 决定的 **seq 分段坐标系**

通信 kernel 会把自己要拉取的 tile 区域，映射成 barrier grid 中的一块矩形区间，再去等待对应 flag ready。

因此更准确地说：

- post-attn 路径：是 **静态规则 + device 公式映射**
- pre-attn 路径：是 **静态 barrier 网格 + device 区间映射**

---

## 2. 为什么容易误以为 Host 端有一张“静态映射表”

因为从现象上看，kernel 启动之前，系统确实已经知道了：

- 每个 rank 的通信输出 buffer 在哪
- 每个 rank 的 barrier buffer 在哪
- 每个 GEMM tile 该等哪个 barrier
- 每个通信 tile 属于哪个 seq shard

这很像 “Host 预先根据 shape 做了一张表”。

但沿代码往下看会发现，这些信息实际上被拆成了两部分：

### 2.1 Host 端准备

Host 端准备的是：

- 远端 buffer 基址数组
- barrier 基址数组
- sync buffer 基址数组
- `bs / seq / nheads / head_dim / world_size / TILE_M`
- `m_per_barrier`
- 如果是动态 seq，再加上 `cusum_seq_lens`

### 2.2 Device 端计算

device 侧再根据这些静态参数，实时求出：

- 当前 `tile_idx` 对应哪个 `bs`
- 当前 tile 覆盖哪个全局 seq 区间
- 当前 tile 写往哪个 `dst_rank`
- 当前 tile 对应哪个 barrier slot

所以“映射”是存在的，但它主要是**规则驱动**而不是**数组查表**。

---

## 3. Post-Attn 路径：Host 端入口在哪里

post-attn 融合路径的外层编排入口在：

- `src/a2a_transpose_gemm/ths_op/all_to_all_transpose_gemm_kernel.cc`

其中核心函数是：

- `AllToAllTransposeGemmOpImpl::forward_impl()`

它负责：

1. 根据输入 shape 计算 GEMM 的 `M/N/K`
2. 取出本地的 comm buffer 和 barrier buffer
3. 在通信 stream 上启动 A2A transpose kernel
4. 在 compute stream 上启动 consumer GEMM
5. 通过 `a2a_signal + barrier_buffer + m_per_barrier` 把两者衔接起来

关键代码位置：

- `src/a2a_transpose_gemm/ths_op/all_to_all_transpose_gemm_kernel.cc`

相关逻辑：

```cpp
int N = ...
int K = ...
int M = ...

torch::Tensor barrier = a2a_op.local_barrier_buffer();
torch::Tensor gemm_input_buffer =
    a2a_op.local_comm_output_buffer().reshape(-1).slice(0, 0, (size_t)M * K).reshape({M, K});

a2a_op.run(...);

auto result = this->gemm_op.forward(
    gemm_input_buffer,
    ...,
    barrier,
    ...,
    opt.use_cuda_core ? this->a2a_op.a2a_signal_ptr() : nullptr,
    a2a_op.m_per_barrier(),
    ...);
```

这段代码说明：

- A2A 的通信输出 buffer，直接被当成 GEMM 的 A 矩阵输入
- barrier 和 `m_per_barrier` 会被显式传给 GEMM kernel

所以 fused 的关键不是“拷完再重排一次”，而是：

> A2A 直接按 GEMM 最终读取的布局把数据写好。

---

## 4. Post-Attn 路径：Host 端到底预计算了哪些静态规则

真正把静态规则准备好的，是：

- `PostAttnAllToAllTransposeOp::create_symetric_buffers()`
- `PostAttnAllToAllTransposeOp::init_all2all_copy_param()`

它们定义在：

- `src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.cc`

### 4.1 `create_symetric_buffers()` 做了什么

它在构造阶段根据固定上限 shape 分配：

#### 1. 通信输出缓冲区

```cpp
this->comm_output_buffers_ = flux_create_tensor_list(
    {this->max_num_comm_buf_, this->bs_, local_seq, this->num_heads_ * this->head_dim_},
    ...);
```

这里直接固定了通信输出的物理布局：

```text
[max_num_comm_buf, bs, local_seq, nheads * head_dim]
```

其中：

- `local_seq = seq / sp_size`

#### 2. barrier buffer

```cpp
this->barrier_buffers_ = flux_create_tensor_list(
    {this->bs_ * ((local_seq + kTileM - 1) / kTileM) + 1},
    c10::ScalarType::Int,
    ...);
```

这里固定了：

- barrier 的数量只按 `bs` 和 `local_seq` 的 `TILE_M` 分块决定
- 最后一个元素额外作为 `a2a_signal`

也就是说，barrier 的编号规则从 Host 端就已经定死了：

```text
barrier_slots = bs * ceil_div(local_seq, TILE_M) + 1
```

#### 3. 指针数组

Host 端还把：

- `comm_output_ptrs_`
- `barrier_ptrs_`
- `sync_ptrs_`

这些 peer base pointer 收集到 host vector 里，再 `cudaMemcpy` 到 device tensor 中，供 kernel 直接索引。

所以，这里最接近“静态映射表”的东西，其实是：

- `output_ptrs[dst_rank]`
- `barrier_ptrs[dst_rank]`
- `sync_ptrs[peer_rank]`

它们是**基址表**，不是**元素地址映射表**。

### 4.2 `init_all2all_copy_param()` 做了什么

在真正 launch kernel 之前，Host 端会把当前输入 shape 折算成 `copy_param_`：

```cpp
int32_t bs = input.size(0);
int32_t local_nheads = ...
int32_t seq_len = ...
int32_t nheads = local_nheads * sp_size_;
int32_t head_dim = input.size(3);

this->copy_param_.bs = bs;
this->copy_param_.nheads = nheads;
this->copy_param_.seq_len = seq_len;
this->copy_param_.head_dim = head_dim;
this->copy_param_.world_size = this->sp_size_;
this->copy_param_.rank = this->sp_rank_;
this->copy_param_.TILE_M = kTileM;
```

这里 `kTileM = 256`，是通信侧的固定 seq tile 粒度。

因此，Host 端真正做的是：

> 把“输入 shape + 并行配置”归约成一组 device 侧可直接使用的静态参数。

---

## 5. Post-Attn 路径：真正的分布式转置映射在哪里定义

真正的映射定义在：

- `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu`

核心函数有两个：

- `get_tile_info()`
- `push_tile_to_dst()`

### 5.1 `get_tile_info()`：线性 tile 编号反解

它的作用是把线性的 `tile_idx` 还原成：

```cpp
{bs_idx, seq_begin, seq_end}
```

核心逻辑：

```cpp
int32_t local_seq_len = params.seq_len / params.world_size;
int32_t num_tiles_per_local_seq = (local_seq_len + params.TILE_M - 1) / params.TILE_M;
int32_t num_tiles_per_seq = num_tiles_per_local_seq * params.world_size;

int32_t bs_idx = tile_idx / num_tiles_per_seq;
int32_t tile_idx_seq = tile_idx % num_tiles_per_seq;
int32_t dst_rank = tile_idx_seq % params.world_size;

int32_t seq_begin =
    tile_idx_seq / params.world_size * params.TILE_M + dst_rank * local_seq_len;
```

它体现的是这样一个隐藏循环：

```cpp
for (bs_idx)
  for (local_tile_idx)
    for (dst_rank)
      tile_idx = ...
```

因此这里的映射不是 Host 端查表，而是 device 端按规则反解。

### 5.2 `push_tile_to_dst()`：真正地址映射

`push_tile_to_dst()` 里才真正做了：

```cpp
dst_rank = tile_info.seq_begin / local_seq_len;
dst_seq_idx = src_seq_idx % local_seq_len;
global_nh = params.rank * local_nheads + src_nh_idx;
```

最终写入：

```cpp
output_ptrs[dst_rank][bs, dst_seq, global_nh, hd]
```

并更新 barrier：

```cpp
dst_tile_idx =
    bs_idx * num_tiles_per_local_seq + (tile_info.seq_begin % local_seq_len) / params.TILE_M;
```

这说明 post-attn 的通信映射本质上是：

- `tile_idx -> {bs, seq shard}`
- `{bs, src_seq, src_nh} -> {dst_rank, dst_seq, global_nh}`
- `{bs, seq tile} -> barrier slot`

全部都由公式定义，而不是由 Host 端显式填一张大表。

---

## 6. Post-Attn 路径：为什么这种“无显式表”的做法成立

关键原因是这条路径有一个重要约束：

```cpp
FLUX_CHECK(local_seq_len % params.TILE_M == 0);
```

这意味着：

- 一个通信 tile 不会跨 rank 的 seq shard 边界
- `dst_rank = seq_begin / local_seq_len` 在整个 tile 内恒定
- `dst_tile_idx` 在整个 tile 内也恒定

因此 device 侧完全可以：

- 先用 `get_tile_info()` 解出 tile 的全局 seq 区间
- 再在 `push_tile_to_dst()` 中只算一次 `dst_rank`
- 然后整个 tile 复用这套映射关系

这就是为什么这里不需要 Host 端把每个元素的目标地址提前展开。

---

## 7. Post-Attn 路径：GEMM 侧如何共享这套“静态坐标系”

这部分是理解 fused overlap 的关键。

### 7.1 `m_per_barrier()` 就是通信 chunk 规则

`PostAttnAllToAllTransposeOp::m_per_barrier()` 直接返回：

```cpp
return this->copy_param_.TILE_M;
```

也就是说：

- GEMM 等待 barrier 的粒度
- 与通信 kernel 发布 barrier 的粒度

是同一套 `TILE_M` 规则。

### 7.2 `gemm_v3_post_attn_a2a_transpose_kernel.hpp` 把这套规则传进 GEMM

在：

- `src/a2a_transpose_gemm/gemm_v3_post_attn_a2a_transpose_kernel.hpp`

里，`to_gemm_args_impl()` 会把：

- `barrier_buffer`
- `rank`
- `world_size`
- `m_per_barrier`

一起塞进 CUTLASS kernel args：

```cpp
return GemmArguments{
    ...,
    args.barrier_buffer,
    args.rank,
    args.world_size,
    args.m_per_barrier};
```

### 7.3 consumer GEMM 再把 work tile 映射回 barrier chunk

真正消费 barrier 的逻辑在：

- `src/a2a_transpose_gemm/sm90_consumer_gemm_tma_warpspecialized_cooperative.hpp`

kernel 里先拿到 scheduler 给出的：

- `work_tile_info.M_idx`

再计算当前 GEMM tile 覆盖的 barrier chunk：

```cpp
data_chunk_id_start =
    work_tile_info.M_idx * params.TILE_SIZE_M / params.m_per_data_chunk;
data_chunk_id_end = ...
```

然后等待：

```cpp
SystemBarrier::wait_eq(params.ptr_barrier, thread_idx, data_chunk_id_end, 1);
```

或：

```cpp
WarpBarrier::wait_eq(params.ptr_barrier, thread_idx, id, 1);
```

这说明 post-attn fused 的真正契约是：

> 通信侧和计算侧共享同一个 `M` 方向 chunk 坐标系。

而不是：

> Host 端提前生成一张元素级全映射表。

---

## 8. Post-Attn 路径：如果非要说“静态映射表”，它最接近什么

如果一定要用“静态映射表”这个表述，那么 post-attn 这条路径里最接近它的，其实是三样东西：

### 8.1 peer base pointer 表

```text
output_ptrs[rank]
barrier_ptrs[rank]
sync_ptrs[rank]
```

它们由 Host 准备、device 索引。

### 8.2 barrier 槽位规则

```text
slot = bs_idx * ceil_div(local_seq, TILE_M) + local_seq_tile_idx
```

### 8.3 GEMM chunk 规则

```text
data_chunk_id = m_range / m_per_barrier
```

这三者拼起来，构成了通信和计算共享的“静态坐标系”。

---

## 9. Pre-Attn `qkv-proj + all_to_all`：为什么它更像“Host 端先定表”

pre-attn 路径的关键区别是：

- 生产者是 GEMM epilogue
- 消费者是后续的 A2A / QKV pack 通信 kernel

所以这里的 barrier 不是 “通信完成后发布给 GEMM”，而是：

- GEMM 先按 tile 产生数据
- epilogue 把 tile ready 发布到 barrier
- 通信 kernel 再按 tile 去等待和消费

### 9.1 Host 端入口

入口在：

- `src/gemm_a2a_transpose/ths_op/gemm_all2all_transpose.cc`

核心编排函数是：

- `GemmAllToAllTransposeOpImpl::forward_impl()`

它先根据输入和权重得到 `m/n/k`，再选出具体 `hparams`，拿到：

- `tile_m`
- `tile_n`

然后调用：

```cpp
int64_t barrier_workspace_size = cutlass_op->get_barrier_workspace_size(gemm_args);
```

### 9.2 barrier grid 的定义

在：

- `src/gemm_a2a_transpose/gemm_v3_pre_attn_a2a_transpose_kernel.hpp`

中，`get_barrier_workspace_size()` 的定义是：

```cpp
std::size_t nflags = ceil_div(args.m, tile_m) * ceil_div(args.n, tile_n);
```

也就是说，Host 端在这里根据：

- GEMM 的 `M/N`
- 选中的 tile shape `tile_m/tile_n`

先确定了一张二维 tile-grid 大小，然后把它展平成一维 barrier flag 数组。

这个东西就是 pre-attn 路径里最像“静态映射表”的结构。

---

## 10. Pre-Attn 路径：这张“静态表”如何被使用

### 10.1 GEMM epilogue 端如何写 flag

在：

- `src/gemm_a2a_transpose/sm90_evt.hpp`

里，epilogue 先构造：

```cpp
tile_layout = make_layout(make_shape(m_tiles, n_tiles), make_stride(n_tiles, 1));
```

然后在 `end()` 中用：

```cpp
int tile_idx = tile_layout(m, n);
Barrier::arrive_inc(params_ptr->barrier_ptr, thread_idx, tile_idx);
```

这说明：

- barrier index 的 flatten 规则是固定的 row-major tile 布局
- 一旦 `problem shape` 和 `tile shape` 确定，这个规则就是静态的

### 10.2 QKV pack A2A 端如何反过来用它

在：

- `src/gemm_a2a_transpose/ths_op/gemm_all2all_transpose.cc`

里，`qkv_pack_a2a_impl()` 会把以下参数打包给通信 kernel：

- `m_per_barrier`
- `n_per_barrier`
- `cusum_seq_lens`
- `local_q_nheads / local_k_nheads / local_v_nheads`

而 `cusum_seq_lens` 则由：

- `reset_cusum_seq_lens()`

在 Host 端根据：

- 均匀 `local_seq_len`
- 或 CPU 侧传入的 `seq_lens_cpu`

先计算出来。

### 10.3 通信 kernel 如何把 tile 映射到 barrier 矩形

在：

- `src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu`

中，`wait_ready()` 会先把当前通信 tile 的逻辑区域转成 producer 侧的 `M/N` 区间：

```cpp
producer_m_begin = ...
producer_m_end = ...
producer_n_begin = ...
producer_n_end = ...
```

再转成 barrier grid 的矩形区间：

```cpp
barrier_m_begin = producer_m_begin / params.m_per_barrier;
barrier_m_end = ...
barrier_n_begin = producer_n_begin / params.n_per_barrier;
barrier_n_end = ...
```

最后等待这个矩形覆盖的所有 flag 为 1。

所以 pre-attn 路径的核心并不是：

> Host 预先把每个元素要去哪里都算好了

而是：

> Host 预先定义好了 producer tile-grid 的 barrier 坐标系，device 再把通信 tile 区域映射到这张静态 grid 上。

---

## 11. CUTLASS scheduler 这一层：有没有 Host 端的“静态表”

这个问题要区分两种调度器。

### 11.1 PersistentScheduler

在 post-attn 这条路径中，`tile_scheduler()` 的选择是：

```cpp
if constexpr (hparams.gemm_kind() == _GemmStreamK{}) {
  return StreamKScheduler;
} else {
  return PersistentScheduler;
}
```

如果最终使用的是 `PersistentScheduler`，那么 CUTLASS 自身也**没有额外的 scheduler workspace 表**。

在：

- `3rdparty/cutlass/include/cutlass/gemm/kernel/sm90_tile_scheduler.hpp`

里可以看到：

```cpp
get_workspace_size(...) { return 0; }
initialize_workspace(...) { return Status::kSuccess; }
```

也就是说，这种情况下：

- scheduler 也是按公式算 tile
- 不会在 Host 端生成额外的调度映射表

### 11.2 StreamKScheduler

如果 hparams 选中的是 `StreamK`，情况就不一样了。

在：

- `3rdparty/cutlass/include/cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp`

里，`get_workspace_size()` 和 `initialize_workspace()` 都是实质实现，不再是 no-op。

而它们会在：

- `3rdparty/cutlass/include/cutlass/gemm/device/gemm_universal_adapter.h`

中的 `GemmUniversalAdapter::initialize()` 阶段，由 Host 端先调用：

```cpp
GemmKernel::initialize_workspace(args, workspace, stream, cuda_adapter);
params_ = GemmKernel::to_underlying_arguments(args, workspace);
```

所以：

- 如果你讨论的是 CUTLASS scheduler 级别的“静态映射”
- 那它只在 StreamK 等需要 workspace 的调度器里成立

但这仍然不是 Ulysses 通信路径自己的元素级映射表。

---

## 12. 用一句话分别总结两条路径

### 12.1 Post-Attn `all_to_all_transpose + gemm`

Host 端没有显式生成 `src -> dst` 映射表。

它只做：

- 对称缓冲区分配
- 指针表准备
- barrier chunk 规则确定
- `TILE_M / m_per_barrier` 规则传递

真正映射定义在：

- `get_tile_info()`
- `push_tile_to_dst()`

### 12.2 Pre-Attn `qkv-proj + all_to_all`

Host 端会先根据 `problem shape + tile shape` 定义一张 barrier tile-grid。

这张 grid 是：

- `ceil_div(M, tile_m) x ceil_div(N, tile_n)`

的展平 flag 数组。

通信 kernel 再在 device 端把自己的 tile 区域映射到这张静态 grid 上。

---

## 13. “具体逻辑定义在哪里” 的定位清单

如果只看 **post-attn 路径**：

- Host 编排入口：
  `src/a2a_transpose_gemm/ths_op/all_to_all_transpose_gemm_kernel.cc`
- Host 静态规则准备：
  `src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.cc`
- `m_per_barrier()` 定义：
  `src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.h`
- device 侧 tile 反解与地址映射：
  `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu`
- GEMM 消费侧按 `M` chunk 等 barrier：
  `src/a2a_transpose_gemm/sm90_consumer_gemm_tma_warpspecialized_cooperative.hpp`
- barrier 与 `m_per_barrier` 传入 CUTLASS kernel args：
  `src/a2a_transpose_gemm/gemm_v3_post_attn_a2a_transpose_kernel.hpp`

如果看 **pre-attn QKV 路径**：

- Host 编排入口：
  `src/gemm_a2a_transpose/ths_op/gemm_all2all_transpose.cc`
- barrier grid 大小定义：
  `src/gemm_a2a_transpose/gemm_v3_pre_attn_a2a_transpose_kernel.hpp`
- epilogue 侧 tile -> barrier index flatten 规则：
  `src/gemm_a2a_transpose/sm90_evt.hpp`
- Host 端 `cusum_seq_lens` 准备：
  `src/gemm_a2a_transpose/ths_op/gemm_all2all_transpose.cc`
- device 侧通信 tile -> barrier 矩形区间映射：
  `src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu`

如果再往下追 **CUTLASS scheduler workspace**：

- Flux 默认的 `run/initialize` 封装：
  `include/flux/cuda/gemm_impls/gemm_operator_base_default_impl.hpp`
- CUTLASS device adapter 的 Host 初始化入口：
  `3rdparty/cutlass/include/cutlass/gemm/device/gemm_universal_adapter.h`
- Persistent scheduler：
  `3rdparty/cutlass/include/cutlass/gemm/kernel/sm90_tile_scheduler.hpp`
- StreamK scheduler：
  `3rdparty/cutlass/include/cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp`

---

## 14. 最终总结

这次追代码后，最重要的结论是：

### 14.1 不要把“Host 端静态规则”误认为“Host 端显式映射表”

在 Ulysses fused post-attn 路径里，Host 端预计算的是：

- buffer layout
- pointer arrays
- barrier chunking rule
- `m_per_barrier`

而不是：

- 每个 tile / 每个元素的完整目标地址表

### 14.2 真正的通信地址映射定义在 device 公式里

post-attn 路径的实际定义核心就是：

- `get_tile_info()`
- `push_tile_to_dst()`

### 14.3 pre-attn 路径的“静态表”本质是 barrier tile-grid

它是：

- 由 GEMM `problem shape + tile shape` 定义
- 由 epilogue 发布
- 由通信 kernel 区间等待

### 14.4 CUTLASS scheduler 的 Host workspace 只是一层额外调度信息

它与 Ulysses 通信地址映射相关，但不是同一件事。

特别是：

- PersistentScheduler 下甚至没有额外 workspace 表
- StreamK 下才会有 Host 侧 scheduler workspace 初始化

因此，若要精确回答“根据输入 shape 在 Host 端预计算静态映射表的逻辑定义在哪里”，答案应分成两层：

1. **Ulysses 通信层本身**
   主要定义在 `post_attn_all_to_all_transpose_op.cc` 与 `post_attn_a2a_transpose_impls.cu`
2. **CUTLASS 调度层**
   定义在 `gemm_v3_post_attn_a2a_transpose_kernel.hpp`、`sm90_consumer...hpp` 和 CUTLASS scheduler 文件中

而“显式的、元素级的 Host 映射表”，在这条 post-attn 路径里其实并不存在。
