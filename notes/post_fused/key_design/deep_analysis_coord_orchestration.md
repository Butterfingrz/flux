# Post-Attention A2A Communication Kernel — Coord 编排设计深度分析

本文聚焦 `post_attn_a2a_transpose_impls.cu` 中定义的 A2A 通信 kernel，深入剖析其**坐标编排 (Coord Orchestration)** 的设计思路：即如何将一个线性的 tile/thread 编号，映射成分布式转置所需的 src/dst 地址和 barrier slot。

---

## 一、全局视角：通信 Kernel 在 Fused 架构中的角色

```
                       User Stream                          Compute Stream (高优先级)
                      ────────────                         ─────────────────────────
                           │                                        │
  cudaEventRecord ─────────┼───────────────────────────────>  cudaStreamWaitEvent
                           │                                        │
  A2A Kernel 启动 ─────────┤                                        │
    bid==0 写 a2a_signal=1 │                                        │
                           │                        CU_STREAM_WAIT_VALUE(a2a_signal==1)
                           │                                        │
                           │                          GEMM Kernel 启动 (consumer)
    A2A 完成一个 tile ──────┤                            │
    atomicAdd + release ───┼─── barrier[slot]=1 ──────> wait_eq(barrier[slot], 1)
    store                  │                            TMA load → MMA compute
                           │                                        │
                           │                        cudaEventRecord(compute_event)
  cudaStreamWaitEvent <────┼────────────────────────────────────────┘
  reset_signals            │
```

A2A kernel 的核心职责：
1. 将 attention 输出从 `[bs, local_nheads, seq_len, hd]` 按分布式转置规则，P2P 写入各 dst_rank 的对称 comm buffer
2. 每完成一个 tile 的写入，通过 barrier 发布信号，通知 GEMM consumer 可以开始消费

---

## 二、坐标空间定义：三套 Coord 体系

整个 Fused 设计涉及三套相互关联的坐标系。理解它们的对应关系，是理解 Coord 编排的关键。

### 2.1 输入坐标系 (Source Coord)

```
input: [bs, local_nheads, seq_len, head_dim]
       ───  ───────────  ───────  ────────
        │        │          │         │
        │        │          │         └─ 连续维度，向量化读取
        │        │          └─ 全局 seq，跨所有 rank
        │        └─ 本 rank 持有的 head 数 = nheads / world_size
        └─ batch
```

这是 attention 输出的物理布局。每个 rank 持有**所有 seq 位置**的**部分 head**。

### 2.2 输出坐标系 (Destination Coord)

```
output_ptrs[dst_rank]: [bs, local_seq_len, nheads, head_dim]
                        ───  ─────────────  ─────  ────────
                         │        │           │        │
                         │        │           │        └─ 连续
                         │        │           └─ 全局 nheads = local_nheads * world_size
                         │        └─ 本 rank 负责的 seq 段 = seq_len / world_size
                         └─ batch
```

这是 GEMM 期望的输入布局。每个 rank 持有**部分 seq**的**所有 head**。reshape 后即为 `[M, K]` 其中 `M = bs * local_seq_len`, `K = nheads * head_dim`。

### 2.3 Barrier 坐标系 (Barrier Slot Coord)

```
barrier_ptrs[dst_rank]: [num_barrier_slots]
                         ─────────────────
  slot = bs_idx * num_tiles_per_local_seq + local_seq_tile_idx

  其中:
    num_tiles_per_local_seq = ceil_div(local_seq_len, TILE_M)
    local_seq_tile_idx = (seq_begin % local_seq_len) / TILE_M
```

Barrier 是一维数组，slot 编号按 `(batch, seq_tile)` 行优先展平。每个 slot 精确对应目标 rank 上的一个 `TILE_M` 大小的 seq 块。

**关键等式：barrier slot 与 GEMM M 维度的对应关系**

GEMM 侧看到的 M 坐标为 `M = bs_idx * local_seq_len + seq_idx`。因此：
```
barrier_slot = M / TILE_M    (因为 TILE_M = m_per_barrier)
```

这就是通信侧和计算侧能共享同一套 barrier 的根本原因——**barrier slot 编号就是 GEMM M 轴上 TILE_M 粒度的 chunk 编号**。

---

## 三、Kernel 入口与 SM 分配

### 3.1 "空 block" 占位策略 (行 171-178)

```cpp
__global__ void post_attn_all2all_transpose_kernel(const PostAttnAll2AllParams params) {
  int32_t total_tiles = (params.seq_len * params.bs + params.TILE_M - 1) / params.TILE_M;
  int32_t empty_blocks = gridDim.x - params.num_comm_sm;
  if (blockIdx.x < empty_blocks)
    return;                          // ← 前 (sm_count - num_comm_sm) 个 block 直接退出
  int32_t bid = blockIdx.x - empty_blocks;  // ← 有效 block 编号从 0 开始
```

Grid 大小 = `sm_count` (全部 SM)，但只有最后 `num_comm_sm` 个 block 真正工作。这个设计配合 GEMM kernel 的 `sm_margin = sm_margin + num_comm_sm`，实现了：

- GEMM 占用前面的 SM
- A2A 占用后面的 SM
- 两者物理隔离，避免资源争抢

### 3.2 多 CTA 协同一个 Tile (行 186-200)

```cpp
if (params.num_comm_sm > params.world_size) {
    // 多个 block 协同搬运一个 tile
    const int32_t block_per_tile = params.num_comm_sm / params.world_size;
    for (int32_t i = bid / block_per_tile; i < total_tiles; i += params.world_size) {
      ...
      push_tile_to_dst<Element, ElementVec>(bid, block_per_tile, tile_info, params);
    }
} else {
    // 每个 block 独立处理一个 tile
    for (int32_t i = bid; i < total_tiles; i += params.num_comm_sm) {
      ...
      push_tile_to_dst<Element, ElementVec>(bid, 1, tile_info, params);
    }
}
```

当 `num_comm_sm > world_size` 时，将多个 CTA 编成一组（`block_per_tile` 个），协同搬运同一个 tile。组内通过 `bid % block_per_tile` 区分角色，实现工作量的进一步切分。

---

## 四、核心 Coord 映射 #1: `get_tile_info()` — 线性 tile_idx 反解

`get_tile_info()` (行 153-167) 是整个 Coord 编排的起点。它将一个线性的 `tile_idx` 反解为三维语义坐标 `{bs_idx, seq_begin, seq_end}`。

### 4.1 逻辑结构

```cpp
int32_t local_seq_len = params.seq_len / params.world_size;
int32_t num_tiles_per_local_seq = (local_seq_len + params.TILE_M - 1) / params.TILE_M;
int32_t num_tiles_per_seq = num_tiles_per_local_seq * params.world_size;

int32_t bs_idx = tile_idx / num_tiles_per_seq;
int32_t tile_idx_seq = tile_idx % num_tiles_per_seq;
int32_t dst_rank = tile_idx_seq % params.world_size;       // round-robin 交错

int32_t seq_begin = tile_idx_seq / params.world_size * params.TILE_M
                  + dst_rank * local_seq_len;
int32_t seq_end = min(seq_begin + params.TILE_M, params.seq_len);
```

### 4.2 隐含的三层循环与交错策略

这段代码等价于以下嵌套循环的线性化：

```
for bs_idx in [0, bs):                             // 最外层: batch
  for local_tile in [0, num_tiles_per_local_seq):  // 中间层: seq tile
    for dst_rank in [0, world_size):               // 最内层: 目标 rank
      tile_idx = bs_idx * num_tiles_per_seq
               + local_tile * world_size
               + dst_rank
```

**最内层按 dst_rank 交错**是关键的负载均衡设计。它保证了：

- 相邻的 tile_idx 发往不同的 dst_rank
- 每个 CTA 在循环中轮流处理发往不同 rank 的 tile
- P2P 写入的目标分散到所有 peer，避免单一 NVLink 链路成为瓶颈

### 4.3 `seq_begin` 的含义

```
seq_begin = local_tile * TILE_M + dst_rank * local_seq_len
```

这里 `local_tile * TILE_M` 是 tile 在目标 rank 本地 seq 段内的偏移；`dst_rank * local_seq_len` 是该 rank 的 seq 段在全局坐标中的起始位置。因此 `seq_begin` 是**全局 seq 坐标**。

### 4.4 约束: `local_seq_len % TILE_M == 0`

这个约束 (行 433 强制检查) 确保一个 tile 不会跨越 rank 的 seq 边界。数学上：

```
seq_begin 属于 [dst_rank * local_seq_len, (dst_rank+1) * local_seq_len)
seq_end   属于 (dst_rank * local_seq_len, (dst_rank+1) * local_seq_len]
```

因此整个 tile 只对应唯一的 `dst_rank`。这避免了 tile 内部需要处理跨 rank 分裂的复杂逻辑。

---

## 五、核心 Coord 映射 #2: `push_tile_to_dst()` — 元素级地址计算

`push_tile_to_dst()` (行 92-151) 在一个 tile 内部，将每个元素从 src 坐标映射到 dst 坐标，并执行 P2P 远程写入。

### 5.1 目标 rank 确定 (只算一次)

```cpp
const int32_t dst_rank = tile_info.seq_begin / local_seq_len;
```

由于 `local_seq_len % TILE_M == 0` 的约束，整个 tile 共享同一个 `dst_rank`。

### 5.2 向量化与线程工作分配

```cpp
const int32_t vec_head_dim = head_dim / (sizeof(ElementVec) / sizeof(Element));
                             // 当 aligned 时 ElementVec=uint4 (128bit), 8 个 BF16
const int32_t vec_hidden_dim = vec_head_dim * nheads;
const int32_t tile_seq_len = tile_info.seq_end - tile_info.seq_begin;
const int32_t nelems = vec_head_dim * local_nheads * tile_seq_len;
```

一个 tile 的总工作量 = `vec_head_dim × local_nheads × tile_seq_len` 个向量元素。多个 CTA (`block_per_tile` 个) 的所有线程以 stride 方式并行处理。

### 5.3 线性索引 → 三维 src 坐标

```cpp
for (int32_t i = group_id * blockDim.x + threadIdx.x; i < nelems; i += num_threads_group) {
    int32_t src_hd_idx  = i % vec_head_dim;                          // head_dim 维
    int32_t src_seq_idx = (i / vec_head_dim) % tile_seq_len + tile_info.seq_begin;  // 全局 seq
    int32_t src_nh_idx  = i / (vec_head_dim * tile_seq_len);         // local head
```

线性化顺序为 `(local_nheads, tile_seq_len, vec_head_dim)`，即：
- 最内层遍历 head_dim 的向量化分量（连续读取，利用向量化指令）
- 中间层遍历 tile 内的 seq 位置
- 最外层遍历 local head

### 5.4 src 坐标 → dst 坐标的转置映射

```cpp
int32_t dst_seq_idx = src_seq_idx % local_seq_len;   // 全局 seq → 目标 rank 本地 seq
```

**源地址**（输入侧，本 rank 的 input buffer）：
```cpp
ElementVec *vec_input_ptr = input_ptr
    + bs_idx * local_seq_len * vec_hidden_dim    // batch 偏移
    + src_seq_idx * vec_head_dim;                // 定位到 (bs, src_nh, src_seq) 的行起始
// 最终读取: vec_input_ptr[src_nh_idx * seq_len * vec_head_dim + src_hd_idx]
```

注意源布局是 `[bs, local_nheads, seq_len, head_dim]`。`src_seq_idx` 是全局 seq 坐标，`src_nh_idx` 是 local head 索引。

**目标地址**（输出侧，dst_rank 的对称 comm buffer）：
```cpp
ElementVec *vec_output_ptr = output_ptrs[dst_rank]
    + bs_idx * local_seq_len * vec_hidden_dim    // batch 偏移
    + dst_seq_idx * vec_hidden_dim;              // 本地 seq 偏移 × 全局 hidden_dim
// 最终写入: vec_output_ptr[(rank * local_nheads + src_nh_idx) * vec_head_dim + src_hd_idx]
```

目标布局是 `[bs, local_seq_len, nheads, head_dim]`。关键的转置发生在 head 维度：

```
全局 head 索引 = params.rank * local_nheads + src_nh_idx
```

这里 `params.rank` 是发送方的 rank。每个 rank 贡献的 head 在全局 head 空间中占据连续的 `[rank * local_nheads, (rank+1) * local_nheads)` 区间。

### 5.5 转置映射的本质

综合来看，`push_tile_to_dst()` 实现的映射是：

```
input[bs, src_nh, src_seq, hd]
  ↓
  src_nh ∈ [0, local_nheads)           → 本 rank 持有的 head
  src_seq ∈ [seq_begin, seq_end)       → tile 覆盖的全局 seq 区间
  dst_rank = seq_begin / local_seq_len → 这段 seq 归属的目标 rank
  dst_seq = src_seq % local_seq_len    → 在目标 rank 本地的 seq 偏移
  global_nh = rank * local_nheads + src_nh  → 发送方 rank 的 head 在全局空间的位置
  ↓
output_ptrs[dst_rank][bs, dst_seq, global_nh, hd]
```

这是一步完成 all-to-all + transpose 的闭式公式映射，没有任何中间缓冲或分步操作。

---

## 六、核心 Coord 映射 #3: Barrier 发布协议

Barrier 是衔接 A2A 和 GEMM 的关键桥梁。行 136-150 实现了 tile 完成后的信号发布。

### 6.1 Barrier Slot 编号计算

```cpp
int32_t num_tiles_per_local_seq = (local_seq_len + params.TILE_M - 1) / params.TILE_M;
int32_t dst_tile_idx =
    bs_idx * num_tiles_per_local_seq + (tile_info.seq_begin % local_seq_len) / params.TILE_M;
```

`dst_tile_idx` 就是 barrier slot 编号。它的语义是：**在目标 rank 上，第 `bs_idx` 个 batch 的第几个 seq tile**。

这与 GEMM 侧计算 `data_chunk_id` 的方式完全对齐：
```cpp
// GEMM consumer 侧 (sm90_consumer_gemm_tma_warpspecialized_cooperative.hpp)
data_chunk_id = work_tile_info.M_idx * TILE_SIZE_M / m_per_data_chunk;
```

其中 `M_idx` 是 GEMM tile 在 M 轴上的编号，`M = bs * local_seq_len`，`m_per_data_chunk = TILE_M = 256`。两者的编号空间完全一致。

### 6.2 完成计数协议

```cpp
__syncthreads();                                    // (1) CTA 内所有线程完成写入

if (threadIdx.x == 0) {
    asm volatile("fence.acq_rel.sys;\n");           // (2) 系统级内存屏障
    int32_t rank_cnt = atomicAdd_system(dst_barrier, -1);  // (3) 原子递减
    if (rank_cnt - 1 == -1 * world_size * block_per_tile) {
        asm volatile("st.global.release.sys.b32 [%0], 1;\n" : : "l"(dst_barrier));  // (4)
    }
}
```

**为什么需要计数而不是直接置 1？**

一个目标 tile 的数据来自**所有 world_size 个 rank**（每个贡献 `local_nheads` 个 head），且每个 rank 可能用 `block_per_tile` 个 CTA 协同搬运。因此总共有 `world_size × block_per_tile` 个贡献者。

计数协议：
- 初始值 = 0
- 每个贡献者完成后执行 `atomicAdd(-1)`
- 当计数达到 `-world_size * block_per_tile` 时，说明所有贡献者都已完成
- 最后一个完成者负责将 barrier 写为 1（`st.release.sys`）

### 6.3 内存序保证

四步操作构成完整的 release-acquire 协议：

| 步骤 | 操作 | 作用 |
|------|------|------|
| (1) `__syncthreads()` | CTA 内同步 | 保证本 CTA 所有线程的 store 已提交 |
| (2) `fence.acq_rel.sys` | 系统级 fence | 保证之前所有 store 对全系统可见 |
| (3) `atomicAdd_system` | 原子计数 | 跨 rank 的 completion counting |
| (4) `st.release.sys` | release store | 发布就绪信号，与 GEMM 的 `ld.acquire.sys` 配对 |

GEMM 消费侧使用 `ld.global.acquire.sys` (在 `system_barrier.hpp:41`) 读取 barrier，形成完整的 release-acquire pair，保证数据可见性。

---

## 七、三种 Kernel 变体的 Coord 差异

### 7.1 `post_attn_all2all_transpose_kernel` (行 170-201)

- 输入布局: `[bs, local_nheads, seq_len, hd]` — head 和 seq 需要转置
- 使用 `get_tile_info()` + `push_tile_to_dst()` 做闭式坐标映射
- Tile 粒度按全局 seq 切分，通过 round-robin 交错分配到不同 rank
- **有转置**：输入按 `(nheads, seq)` 排列，输出按 `(seq, nheads)` 排列

### 7.2 `post_attn_all2all_kernel` (行 275-301)

- 输入布局: `[bs, seq_len, local_nheads, hd]` — seq 已在外层，head 已在内层
- 使用 CuTe 的 `make_tensor` + `recast<ElementVec>` 描述布局
- **无转置**：输入输出的 (seq, nheads) 排列相同，只做 all-to-all 重分布
- 直接用 `gOutput_vec(bs, seq, hd) = gInput_vec(bs, seq, hd)` 拷贝

Coord 编排的关键差异：
```cpp
// 输入布局: (bs, world_size, local_seq, local_hidden_dim)   ← 按 rank shard 展开 seq
// 输出布局: (bs, local_seq, world_size, local_hidden_dim)   ← 按 rank shard 展开 nheads
auto gInput_per_group = mInput(_, remote_rank, _, _);     // 取出发往 remote_rank 的 seq 段
auto gOutput_per_group = mOutput(_, _, params.rank, _);   // 写入自己贡献的 head 段
```

### 7.3 `post_attn_all2all_dyn_seq_kernel` (行 387-414)

- 与 7.2 类似，但支持**非均匀 seq 分布**
- 使用 `cusum_seq_lens[]` 数组确定每个 rank 的 seq 段起止
- stride 不再假设均匀，而是显式计算：
  ```cpp
  int64_t stride_input_bs = (int64_t)total_seq_len * local_hidden_dim;
  int64_t stride_output_bs = (int64_t)remote_rank_local_seq_len * local_hidden_dim * world_size;
  ```

---

## 八、Coord 编排与 GEMM Consumer 的桥接

### 8.1 零拷贝桥接

Host 端在 `all_to_all_transpose_gemm_kernel.cc` 中：
```cpp
torch::Tensor gemm_input_buffer =
    a2a_op.local_comm_output_buffer().reshape(-1).slice(0, 0, M*K).reshape({M, K});
```

A2A 写入的 `[bs, local_seq_len, nheads, head_dim]` 直接被 reshape 为 `[M, K]`：
- `M = bs * local_seq_len`
- `K = nheads * head_dim`

这是物理上同一块内存的不同视图，不涉及任何数据移动。

### 8.2 Barrier Coord 对齐

A2A 侧 barrier slot 编号:
```
slot = bs_idx * ceil_div(local_seq_len, TILE_M) + local_seq_tile_idx
     = (bs_idx * local_seq_len + seq_offset) / TILE_M
     = M_offset / TILE_M
```

GEMM 侧 data chunk 编号:
```
chunk = M_idx * TILE_SIZE_M / m_per_data_chunk
```

当 `m_per_data_chunk = TILE_M` 时（`m_per_barrier()` 返回 `copy_param_.TILE_M`），两者的编号空间完全一致。

如果 GEMM 的 `TILE_SIZE_M` 跨越多个 barrier chunk，GEMM consumer 会等待所有覆盖的 chunk：
```cpp
for (int id = data_chunk_id_start; id <= data_chunk_id_end; ++id) {
    SystemBarrier::wait_eq(params.ptr_barrier, thread_idx, id, 1);
}
```

### 8.3 完整的 Coord 映射链

```
                        A2A 通信侧                              GEMM 计算侧
                    ─────────────────                        ─────────────────
线性 tile_idx ──→ get_tile_info()
                    │
                    ├─ bs_idx
                    ├─ dst_rank = seq_tile % world_size
                    └─ seq_begin, seq_end (全局坐标)
                          │
                    push_tile_to_dst()
                    │
                    ├─ src: input[bs, nh, seq, hd]
                    ├─ dst: output_ptrs[dst_rank][bs, dst_seq, global_nh, hd]
                    └─ barrier_slot = bs * tiles_per_local_seq
                                    + local_seq_tile
                          │
                    atomicAdd → release store ────────────→ ld.acquire (wait_eq)
                          barrier[slot] = 1                    │
                                                          data_chunk_id = M / TILE_M
                                                               │
                                                          与 barrier slot 对齐
                                                               │
                                                          TMA load A[M_range, :]
                                                          MMA compute
                                                          Epilogue store
```

---

## 九、设计哲学总结

### 9.1 "静态规则 + Device 公式" 而非 "Host 查表"

Host 端只准备：
- 对称 buffer 基址数组 (`output_ptrs[]`, `barrier_ptrs[]`)
- 标量参数 (`bs, seq_len, nheads, head_dim, world_size, rank, TILE_M`)

Device 端通过闭式公式实时计算所有坐标映射。不存在任何 Host 端预生成的元素级映射表。

### 9.2 三个关键约束使闭式公式成立

| 约束 | 作用 |
|------|------|
| `local_seq_len % TILE_M == 0` | tile 不跨 rank 边界，dst_rank 在 tile 内恒定 |
| `nheads % world_size == 0` | head 均匀分配，`local_nheads` 为整数 |
| Comm buffer 布局 = GEMM 输入布局 | reshape 即为零拷贝，barrier slot = M chunk |

### 9.3 Round-Robin 交错的负载均衡意义

`dst_rank = tile_idx_seq % world_size` 使得相邻 tile 发往不同 rank，确保：
- 同一 CTA 在循环中交替写不同 rank，分散 NVLink 压力
- 所有 rank 几乎同时收到第一个 tile 的数据，减少 GEMM 等待延迟
- 全局负载在 rank 间均衡分布
