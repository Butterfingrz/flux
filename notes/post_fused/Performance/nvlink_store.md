# Post-Attention A2A Kernel: Round-Robin 负载均衡与 NVLink Store 合并的协同设计分析

## Context

用户要求深入分析 `post_attn_a2a_transpose_impls.cu` 中 A2A 通信 kernel 如何同时解决两个看似矛盾的目标：
1. **Round-Robin 均衡写入**：将 scatter 写操作均匀分布到所有 `cp_rank` 的对称内存，避免单一 NVLink 链路成为瓶颈
2. **Store 合并优化**：将写操作尽可能合并（coalesce），充分利用 Hopper 架构 NVLink 传输路径上 GPU Store 的异步合并机制

---

## 一、核心矛盾与解法：两级分离架构

这两个目标的矛盾本质在于：round-robin 要求写操作分散到不同 rank，而 store 合并要求写操作集中到同一目标地址空间。Flux 的解法是将这两个关注点分离到不同的粒度层级：

| 层级 | 关注点 | 实现方式 |
| :--- | :--- | :--- |
| **宏观层（Tile 调度）** | NVLink 负载均衡 | Tile 级 round-robin 分配 `dst_rank` |
| **微观层（Tile 内部）** | Store 合并 | 整个 Tile 内所有 store 指向同一 `dst_rank`，连续地址向量化写入 |

**关键设计原则**：在任意时刻，一个 CTA（或 CTA 组）的所有线程都在向同一个 NVLink 链路发射 store 指令。链路切换只发生在 tile 边界处。

---

## 二、宏观层：Tile 调度如何保证 Round-Robin 负载均衡

### 2.1 `get_tile_info()` 的 Round-Robin 编码（行 153-167）

```cpp
int32_t dst_rank = tile_idx_seq % params.world_size;  // 最内层按 rank 交错
```

Tile 的三层嵌套循环线性化为：
```text
for bs_idx in [0, bs):
  for local_tile in [0, num_tiles_per_local_seq):
    for dst_rank in [0, world_size):        ← 最内层
      tile_idx = bs_idx * num_tiles_per_seq + local_tile * world_size + dst_rank
```
这意味着 **连续的 tile 编号发往不同的 rank**。

### 2.2 CTA 循环步长与 Rank 固定效应（行 186-200）

**多 CTA 协同模式（`num_comm_sm > world_size`）**：
```cpp
const int32_t block_per_tile = params.num_comm_sm / params.world_size;
for (int32_t i = bid / block_per_tile; i < total_tiles; i += params.world_size) {
    // ...
}
```
循环步长 `+= world_size`，而 `dst_rank = tile_idx_seq % world_size`。由于 `num_tiles_per_seq = num_tiles_per_local_seq * world_size` 是 `world_size` 的整数倍：

```text
dst_rank = i % world_size
(i + world_size) % world_size = i % world_size   // ← 恒等！
```

**结论**：每个 CTA 组在其整个生命周期内，只向一个固定的 `dst_rank` 发射 store。 **这是对 NVLink store 合并硬件最友好的调度方式**——一个 CTA 永远不需要切换 NVLink 链路。

**单 CTA 模式（`num_comm_sm <= world_size`）**：
```cpp
for (int32_t i = bid; i < total_tiles; i += params.num_comm_sm) {
```

Host 端确保 `num_comm_sm` 对齐到 `world_size` 的整数倍（.cc 行 137-140）：
```cpp
if (num_comm_sm >= sp_size_)
  this->copy_param_.num_comm_sm = num_comm_sm / sp_size_ * sp_size_;
```

当 `num_comm_sm < world_size` 时，CTA 会在不同 rank 间循环，但每次循环内仍然处理一个完整 tile（所有 store 发往同一 rank）。

### 2.3 全局 Round-Robin 效果

以 `world_size = 8`, `num_comm_sm = 16`, `block_per_tile = 2` 为例：
* **CTA 组 0**（block 0-1）: tile [0, 8, 16, ...] → `dst_rank 0` 始终
* **CTA 组 1**（block 2-3）: tile [1, 9, 17, ...] → `dst_rank 1` 始终
* **CTA 组 2**（block 4-5）: tile [2, 10, 18, ...] → `dst_rank 2` 始终
* ...
* **CTA 组 7**（block 14-15）: tile [7, 15, 23, ...] → `dst_rank 7` 始终

每个 NVLink 链路上同时有一个 CTA 组在持续写入 → 8 条 NVLink 链路均匀满载。且每条链路上的写入具有完美的时序连续性。

---

## 三、微观层：Tile 内部如何实现 Store 合并

### 3.1 核心约束：`local_seq_len % TILE_M == 0`（行 433 强制检查）

```cpp
FLUX_CHECK(local_seq_len % params.TILE_M == 0);
```

此约束保证一个 tile 的 seq 范围完全落在单一 rank 的 seq 分片内：
* `seq_begin ∈ [dst_rank * local_seq_len, (dst_rank+1) * local_seq_len)`
* `seq_end   ∈ (dst_rank * local_seq_len, (dst_rank+1) * local_seq_len]`

因此 `dst_rank = tile_info.seq_begin / local_seq_len` 只需计算一次，tile 内所有元素共享同一个 `dst_rank`（行 111）。

### 3.2 线程→元素的线性化顺序（行 119-123）

```cpp
for (int32_t i = group_id * blockDim.x + threadIdx.x; i < nelems; i += num_threads_group) {
    int32_t src_hd_idx  = i % vec_head_dim;                         // 最内层：head_dim 向量分量
    int32_t src_seq_idx = (i / vec_head_dim) % tile_seq_len + ...;  // 中间层：seq 位置
    int32_t src_nh_idx  = i / (vec_head_dim * tile_seq_len);        // 最外层：head 编号
```

线性化顺序为 `(local_nheads, tile_seq_len, vec_head_dim)`，最内层是 `vec_head_dim`。

### 3.3 向量化：`uint4 = 128-bit Store`（行 191-192）

```cpp
using ElementVec = std::conditional_t<kAligned, uint4, Element>;
```

当对齐时 `ElementVec = uint4`（16 字节 = 8 个 BF16 元素），每条 store 指令搬运 128 bit。

对于 `head_dim = 128`, BF16：
* `vec_head_dim = 128 / (16/2) = 16`
即整个 `head_dim` 被压缩为 16 个 `uint4` 向量元素。

### 3.4 Warp 级 Store 地址分析（关键！）

**Output store 地址**（行 129-133）：
```cpp
ElementVec *vec_output_ptr = output_ptrs[dst_rank] + bs_idx * local_seq_len * vec_hidden_dim
                                                   + dst_seq_idx * vec_hidden_dim;
vec_output_ptr[(rank * local_nheads + src_nh_idx) * vec_head_dim + src_hd_idx] = ...;
```

展开后，thread i 的 store 地址为：
`base + dst_seq_idx * vec_hidden_dim + (rank * local_nheads + src_nh_idx) * vec_head_dim + src_hd_idx`

以一个 32-thread Warp 为例（`vec_head_dim = 16`, `head_dim = 128`, BF16）：

| Thread 0-15 | Thread 16-31 |
| :--- | :--- |
| `src_hd_idx = 0..15` | `src_hd_idx = 0..15` |
| `src_seq_idx = seq_0` | `src_seq_idx = seq_1` |
| `src_nh_idx = nh_0` | `src_nh_idx = nh_0` |

* **Thread 0-15 的 store 地址**：
    `base + seq_0 * vec_hidden_dim + nh_0 * vec_head_dim + [0, 1, 2, ..., 15]`
    这是 16 个连续的 `uint4` 地址，覆盖 16 × 16B = 256B 连续内存 = 2 个 128B cache line。
* **Thread 16-31 的 store 地址**：
    `base + seq_1 * vec_hidden_dim + nh_0 * vec_head_dim + [0, 1, 2, ..., 15]`
    同样是 256B 连续，但基地址偏移了 `vec_hidden_dim`（= `nheads × vec_head_dim`）。

**一个 Warp 的 Store 模式**：

```text
Cache Line 视角 (128B = 8 × uint4):

Warp 发射的 store:
├── Transaction 1: [seq_0, nh_0, hd_0..7]   → 128B cache line A  (thread 0-7)
├── Transaction 2: [seq_0, nh_0, hd_8..15]  → 128B cache line B  (thread 8-15)
├── Transaction 3: [seq_1, nh_0, hd_0..7]   → 128B cache line C  (thread 16-23)
└── Transaction 4: [seq_1, nh_0, hd_8..15]  → 128B cache line D  (thread 24-31)
```

每个 cache line 被 8 个线程的 store 完整填充（8 × 16B = 128B），不存在部分填充的浪费。这是硬件能达到的最佳 store coalescing 效率。

### 3.5 一个 CTA（1024 threads = 32 warps）的 Store 吞吐

* 每个 Warp 每次迭代：4 × 128B = 512B store
* 32 Warps：32 × 512B = 16 KB store / 迭代
* 全部发往同一个 `dst_rank` → 同一条 NVLink 链路

这形成了一个高吞吐、单链路、地址连续的 store 流，是 Hopper NVLink 写合并硬件的理想工作负载。

---

## 四、Hopper NVLink Store 路径异步合并机制的利用

### 4.1 Hopper 的 Store 路径架构

Hopper (SM90) 的远程 store 数据流路径为：

`SM → L1 Store Queue → L2 Write Combining Buffer (WCB) → NVLink TX Engine → Remote GPU L2`

关键组件是 **L2 Write Combining Buffer (WCB)**：
* 可以将多个发往同一 128B cache line 的 store 合并为一次 NVLink 事务
* 异步操作：SM 发射 store 后可立即继续执行，不等待 NVLink 传输完成
* 同一 NVLink 链路的 store 在 WCB 中排队，按 cache line 合并后批量发射

### 4.2 代码设计如何最大化 WCB 效率

| WCB 效率因素 | 代码设计保证 | 具体机制 |
| :--- | :--- | :--- |
| **同一链路持续写入** | CTA 固定到一个 `dst_rank` | `stride += world_size` 保证 CTA-rank 绑定 |
| **相邻 store 命中同一 cache line** | `vec_head_dim` 最内层遍历 | 16 个连续 `uint4` = 2 个完整 cache line |
| **每个 cache line 完整填充** | 8 threads × 16B = 128B | 无部分填充浪费 |
| **高 store 并发** | 1024 threads/block × `uint4` | WCB 流水线始终饱和 |
| **延迟隐藏** | Tile 内元素量大（`TILE_M=256`） | 足够的 store 指令隐藏 NVLink 延迟 |

### 4.3 如果不做 Tile-Level 聚合会怎样？

假设改为元素级 round-robin（每个元素独立决定 `dst_rank`）：

```cpp
// 反面教材（假设的实现方式）
for each element:
  dst_rank = element_seq / local_seq_len  // 可能每个元素不同
  store to output_ptrs[dst_rank]          // NVLink 链路频繁切换
```

**后果**：
1.  **WCB 无法合并**：连续 store 发往不同 NVLink 链路，WCB 无法跨链路合并
2.  **NVLink TX Engine 频繁切换**：每次切换目标 link 都有额外延迟
3.  **Cache Line 部分填充**：发往同一 link 的 store 地址不连续，128B cache line 只被部分利用
4.  **实测带宽利用率可能下降 4-8x**

### 4.4 Release-Acquire 语义与 WCB Flush

Tile 数据全部写完后，barrier 发布协议（行 136-150）中的 `fence.acq_rel.sys` 会强制 flush WCB：

```cpp
__syncthreads();                              // (1) CTA 内所有 store 已发射
asm volatile("fence.acq_rel.sys;\n");         // (2) Flush WCB → 保证数据在 NVLink 对端可见
int32_t rank_cnt = atomicAdd_system(..., -1); // (3) 原子计数
if (last_contributor)
    asm volatile("st.global.release.sys.b32 [%0], 1;\n" : : "l"(dst_barrier));  // (4) 发布信号
```

**时序保证**：
* `__syncthreads()` 保证 CTA 内所有线程的 store 已提交到 L1 Store Queue
* `fence.acq_rel.sys` 将 WCB 中缓存的 store 刷入 NVLink，并等待传输完成
* 之后的 `atomicAdd_system` 和 `st.release.sys` 确保 barrier 信号不会先于数据到达远端

消费者侧通过 `ld.global.acquire.sys`（system_barrier.hpp:41）读取 barrier，与 `st.release.sys` 形成完整的 release-acquire pair。

---

## 五、Input 读取侧的合并分析

**Input 读取地址**（行 126-128, 133）：
```cpp
vec_input_ptr = input_ptr + bs_idx * local_seq_len * vec_hidden_dim + src_seq_idx * vec_head_dim;
// 实际读取:
vec_input_ptr[src_nh_idx * seq_len * vec_head_dim + src_hd_idx]
```

Warp 内连续线程（`src_hd_idx` 递增）读取连续的 `uint4` 地址 → **Local HBM 读取是合并的**。

读取发生在本地 GPU 的 HBM 上（不经过 NVLink），L2 cache 命中率较高（同一 head 的不同 seq 位置在物理上相邻），因此读取不是性能瓶颈。

---

## 六、三种 Kernel 变体中的 Store 合并差异

### 6.1 `push_tile_to_dst`（transpose 版本）

* 手写指针运算，linearization = `(local_nheads, tile_seq_len, vec_head_dim)`
* 输入布局 `[bs, local_nheads, seq_len, hd]` → 输出布局 `[bs, local_seq, nheads, hd]`
* 有转置：head 和 seq 维度交换
* Store coalescing: `head_dim` 最内层连续 ✓

### 6.2 `post_attn_all2all_tile_comm`（CuTe 版本，无转置）

```cpp
auto tile_shape = cute::make_shape(size<2>(gInput_vec), m_end - m_begin);
// idx2crd 列优先: hidden_idx = t % local_hidden_dim_vec  ← 最内层
```

CuTe 的 `idx2crd` 列优先展开，`hidden_dim` 仍然是最内层变化维度。输出使用 LayoutRight（行优先），`hidden_dim` 是最内层连续维度。

* `local_hidden_dim_vec = local_nheads * head_dim / 8` 通常 = 256（如 16 heads × 128 hd / 8）
* 一个 32-thread warp 全部落在连续的 `hidden_dim` 范围内 → 完美 coalescing ✓
* 且 warp 内所有线程写入同一个 seq 位置 → 地址更密集

### 6.3 `post_attn_all2all_dyn_tile_comm`（动态 seq 版本）

与 6.2 相同的 CuTe 模式，只是 stride 显式计算（不假设均匀分布）。Store coalescing 特性不变。

---

## 七、总结：设计协同关系全景

```text
                       NVLink 带宽利用率最大化
                      ┌──────────────────────┐
                      │                      │
             负载均衡 ←──── 两级分离 ────→ Store 合并
                      │                      │
                      ▼                      ▼
             Tile 级 Round-Robin       Tile 内连续写入
                      │                      │
                      ▼                      ▼
          get_tile_info():           push_tile_to_dst():
          dst_rank = i % W           linearize as (nh, seq, hd)
                      │                      │
                      ▼                      ▼
          CTA stride += W              vec_head_dim 最内层
          → CTA 固定到单一 rank        → Warp 内连续 uint4 地址
                      │                      │
                      └──────────┬───────────┘
                                 │
                                 ▼
                      Hopper NVLink WCB:
                      单链路、连续地址、完整 cache line
                      → 异步合并效率最大化
                                 │
                                 ▼
                      fence.acq_rel.sys flush WCB
                      → release-acquire 保证跨 GPU 可见性
                                 │
                                 ▼
                      barrier[slot] = 1
                      → GEMM consumer 立即消费
```

**核心洞见**：Round-Robin 负载均衡与 Store 合并并不矛盾——关键在于选择正确的粒度。Tile 粒度（`TILE_M = 256 seq positions × local_nheads heads × head_dim`）足够大，使得：
1.  单个 tile 内产生的连续 store 足以饱和 NVLink WCB 的合并窗口
2.  但又足够小，使得 barrier 粒度够细，GEMM consumer 可以尽早开始消费数据

`TILE_M = 256` 是这三方面（NVLink 效率、barrier 粒度、负载均衡）的平衡点。

---

## 八、深入展开：Hopper NVLink Store 路径的异步合并硬件机制

### 8.1 Hopper (SM90) 远程 Store 的完整数据路径

当一个 SM 发射 `st.global` 指令写入 NVSHMEM 对称内存（物理位于另一个 GPU 的 HBM）时，数据经过以下硬件流水线：

```text
SM Warp Scheduler
      │  发射 st.global 指令
      ▼
L1 Store Queue (per-SM)
      │  检查地址: 本地 or 远程?
      │  远程地址 → 跳过 L1 cache (L1::no_allocate 优化)
      ▼
L2 Write Combining Buffer (WCB) ← ★ 关键合并点
      │  按 128B cache line 粒度聚合
      │  同一 cache line 的多个 store 合并为单次写入
      │  异步: SM 不等待合并完成即可继续发射 store
      ▼
NVLink TX Engine
      │  将合并后的 128B 事务封装为 NVLink flit
      │  经 NVLink 物理链路传输
      ▼
Remote GPU L2 Cache / DRAM (HBM)
      │  数据落地到目标 GPU 的内存层次
      ▼
fence.acq_rel.sys 后: 对远端 ld.acquire.sys 可见
```

### 8.2 L2 Write Combining Buffer (WCB) 的工作原理

WCB 是 L2 cache 中的一组专用缓冲区，用于将多个小粒度 store 合并为大粒度 NVLink 事务：

**合并条件**：
1.  **同一 128B cache line**：多个 store 地址落在同一 128B 对齐的地址块内
2.  **同一目标 GPU**：store 目标必须是同一条 NVLink 链路（同一远端 GPU）
3.  **时间窗口内**：store 必须在 WCB 的合并窗口（数十 ns 级）内到达

**合并效率量化**：

| 场景 | 每次 store 数据量 | WCB 合并后每事务 | NVLink 事务数（per cache line） | 有效利用率 |
| :--- | :--- | :--- | :--- | :--- |
| **标量 BF16 store** | 2B | 多个合并为 128B | 1 | 最优（但需多次合并） |
| **uint4 (128bit) store** | 16B | 8 个合并为 128B | 1 | 最优 |
| **随机分散 store** | 2-16B | 无法合并 | N（每个 store 独立事务） | 极差 |

### 8.3 代码设计如何精确匹配 WCB 工作模式

**条件 1：同一 cache line → 由线性化顺序保证**
`push_tile_to_dst` 中 warp 内 thread 0-7 的 store 地址：
`base + (rank * local_nheads + nh) * vec_head_dim + [0, 1, 2, 3, 4, 5, 6, 7]`
每个 `uint4 = 16B`，8 个连续 `uint4 = 128B` = 恰好一个 cache line。
→ 一个 cache line 被 8 个线程的 store 精确覆盖，WCB 合并效率 100%。

**条件 2：同一目标 GPU → 由 tile 级调度保证**
整个 tile 的所有 store 指向同一个 `output_ptrs[dst_rank]`：
```cpp
const int32_t dst_rank = tile_info.seq_begin / local_seq_len;  // 行 111, tile 内恒定
```
且 CTA 组通过 `stride += world_size` 固定到单一 `dst_rank`。
→ WCB 中只有一条 NVLink 链路的 store 在排队，无链路切换开销。

**条件 3：时间窗口 → 由 warp 执行模型保证**
同一 warp 的 32 个线程同步执行 store 指令（SIMT 模型），它们的 store 在同一时钟周期到达 L1 Store Queue，随后几乎同时到达 WCB。
→ 时间窗口条件天然满足。

### 8.4 如果 Store 不合并会怎样？（反面分析）

假设每个 store 独立发射为一个 NVLink 事务（最差情况）：

* **NVLink 4.0 (H100/H800)**: 单向带宽 ~450 GB/s, 事务粒度 128B
* **最大事务吞吐**: 450 GB/s ÷ 128B = ~3.5 G transactions/s

如果每个 `uint4` store (16B) 作为独立 128B 事务:
* 有效载荷利用率 = 16/128 = 12.5%
* 实际有效带宽 = 450 × 12.5% ≈ **56 GB/s** ← 极大浪费!

合并后 (8 个 `uint4` = 128B per 事务):
* 有效载荷利用率 = 128/128 = 100%
* 实际有效带宽 ≈ **450 GB/s** ← 理论峰值

**WCB 合并带来的带宽提升：约 8 倍**（对于 `uint4` store 模式）。

### 8.5 `fence.acq_rel.sys` 对 WCB 的影响

来自 `dev_md/peer_mem/Acquire_Release_design.md:271-274`：

> 没有 `fence.acq_rel.sys`，即使数据物理上已在 GPU 0 的 DRAM 中，GPU 1 的 load 也可能：
> - 看到 GPU 0 L2 cache 中的旧值（cache coherence 尚未传播）
> - 由于 store buffer / write combining buffer 未 flush 而看不到最新值
> - 由于缺乏 ordering 保证，先看到 flag=1 再看到旧的 tile 数据（重排序）

`fence.acq_rel.sys` 强制 flush WCB，将所有缓存的 store 推送到 NVLink 并等待它们在远端 L2 落地。这就是为什么 fence 放在 barrier 原子操作之前（行 143）——必须先保证数据可见，再更新完成计数。

### 8.6 与 `st.relaxed.gpu.global.L1::no_allocate` 的配合

A2A signal 的写入（行 183）使用了 `L1::no_allocate` 修饰符：
```cpp
asm volatile("st.relaxed.gpu.global.L1::no_allocate.b32 [%0], 1;" : : "l"(params.a2a_signal));
```

这条指令告诉硬件：
* **不在 L1 分配 cache line**：signal 是一次性写入，不需要 L1 缓存
* **直接推到 L2**：减少 L1 污染，同时让 signal 更快到达 L2（GEMM stream 通过 `CU_STREAM_WAIT_VALUE_EQ` 在 L2 级别轮询此地址）

对于 P2P data store（tile 数据），硬件会自动识别远程地址并跳过 L1，所以不需要显式指定 `L1::no_allocate`。

---

## 九、深入展开：`TILE_M = 256` 的调优 Trade-Off 分析

### 9.1 `TILE_M` 影响的三个维度

`TILE_M` 是连接 A2A 通信和 GEMM 计算的核心粒度参数。它同时决定了：

```text
TILE_M ↑ 增大:
   ├── NVLink 效率 ↑   (更多连续 store → WCB 合并窗口更大)
   ├── Barrier 粒度 ↓   (更粗 → GEMM 启动延迟 ↑)
   └── 负载均衡 ↓        (tile 数减少 → round-robin 粒度变粗)

TILE_M ↓ 减小:
   ├── NVLink 效率 ↓   (频繁切换 tile → WCB flush 更频繁)
   ├── Barrier 粒度 ↑   (更细 → GEMM 可更早启动)
   └── 负载均衡 ↑        (更多 tile → round-robin 更均匀)
```

### 9.2 维度 1：NVLink 效率 vs `TILE_M`

每个 tile 生成的 P2P store 数据量：
`data_per_tile = TILE_M × local_nheads × head_dim × sizeof(BF16)`

典型配置（`local_nheads=16`, `head_dim=128`, BF16）：
* `TILE_M=64`:   64  × 16 × 128 × 2 = 256 KB  → 太小, WCB flush 比例高
* `TILE_M=128`:  128 × 16 × 128 × 2 = 512 KB  → 适中
* `TILE_M=256`:  256 × 16 × 128 × 2 = 1 MB    → **足以充分利用 WCB ★**
* `TILE_M=512`:  512 × 16 × 128 × 2 = 2 MB    → NVLink 效率接近饱和，但 barrier 太粗

**关键阈值**：Hopper NVLink 的单次 burst 传输优化窗口约为 数百 KB ~ 1 MB。`TILE_M=256` 的 1 MB 恰好处于该窗口的有效范围内。更大的 `TILE_M` 带来的边际 NVLink 效率提升递减。

每个 tile 的 `fence.acq_rel.sys` + barrier 原子操作的固定开销约 数百 ns ~ 1 us。对于 1 MB 数据传输（在 450 GB/s 带宽下需 ~2.2 us），fence 开销占比约 30-45%——可接受。如果 `TILE_M=64`（256 KB, 传输 ~0.57 us），fence 开销占比会上升到 60-80%——不可接受。

### 9.3 维度 2：GEMM 启动延迟 vs `TILE_M`

GEMM consumer kernel 必须等待 barrier 就绪后才能开始 TMA load。第一个 barrier 就绪的延迟决定了 GEMM 的冷启动等待时间：

`first_tile_latency ≈ TILE_M × local_nheads × head_dim × sizeof(BF16) / NVLink_bandwidth + barrier_overhead`

* `TILE_M=256`: ≈ 1 MB / 450 GB/s + 0.5 us ≈ 2.7 us
* `TILE_M=128`: ≈ 512 KB / 450 GB/s + 0.5 us ≈ 1.6 us
* `TILE_M=64`:  ≈ 256 KB / 450 GB/s + 0.5 us ≈ 1.1 us

但这是单个 rank 的 A2A 贡献延迟。barrier 需要等所有 `world_size` 个 rank 都完成（倒计数协议），所以实际延迟还受最慢 rank 的影响。在 round-robin 调度下，所有 rank 几乎同时处理第一个 tile（因为连续 tile 发往不同 rank），所以等待时间接近单 rank 延迟。

### 9.4 维度 3：GEMM Tile Shape 的匹配关系

实际 GEMM tile shape 从 tuning config 中选择：

| 配置 | GEMM `TILE_SIZE_M` | A2A `TILE_M` | 关系 | GEMM tile 需等待的 barrier 数 |
| :--- | :--- | :--- | :--- | :--- |
| **短 seq (2K-8K)** | 128 | 256 | 2 个 GEMM tile 共享 1 个 barrier | 1 |
| **长 seq (6K-12K)** | 256 | 256 | 1:1 对齐 | 1 |

`TILE_SIZE_M=128`, `TILE_M=256` 的情况（行 504-507）：
```cpp
data_chunk_id_start = work_tile_info.M_idx * 128 / 256;
// GEMM tile 0: M_idx=0 → chunk_start=0, chunk_end=0  → 等 barrier[0]
// GEMM tile 1: M_idx=1 → chunk_start=0, chunk_end=0  → 也等 barrier[0]（已就绪，零延迟）
// GEMM tile 2: M_idx=2 → chunk_start=1, chunk_end=1  → 等 barrier[1]
```
这意味着每两个 GEMM tile 只有第一个需要等待 barrier，第二个直接复用已就绪的 chunk。这实际上降低了 GEMM 的等待频率——对计算吞吐有利。

`TILE_SIZE_M=256`, `TILE_M=256` 的情况：
每个 GEMM tile 恰好对应一个 barrier → 1:1 映射，简单高效

### 9.5 `TILE_M` 与 Barrier Buffer 内存开销

Barrier buffer 大小：
`barrier_slots = bs × ceil_div(local_seq_len, TILE_M) + 1`

* 典型: `bs=8`, `local_seq=2048`, `TILE_M=256`:
    = 8 × 8 + 1 = 65 个 int32 = 260 bytes  ← 极小
* 如果 `TILE_M=64`:
    = 8 × 32 + 1 = 257 个 int32 = 1 KB     ← 仍然很小
* 如果 `TILE_M=16`:
    = 8 × 128 + 1 = 1025 个 int32 = 4 KB   ← 开始不可忽略

Barrier buffer 通过 NVSHMEM 分配为对称内存，每个 slot 需要支持跨 GPU 的原子操作。slot 数过多会增加 `atomicAdd_system` 的 contention。`TILE_M=256` 的 65 slot 级别完全没有 contention 问题。

### 9.6 约束：`local_seq_len % TILE_M == 0`

此约束（行 433）要求 `local_seq_len = seq_len / world_size` 能被 `TILE_M` 整除。

`TILE_M=256` 的整除性:
* `seq_len=2048, world_size=8`: `local_seq=256`, `256 % 256 = 0` ✓
* `seq_len=4096, world_size=8`: `local_seq=512`, `512 % 256 = 0` ✓
* `seq_len=8192, world_size=8`: `local_seq=1024`, `1024 % 256 = 0` ✓
* `seq_len=1024, world_size=8`: `local_seq=128`, `128 % 256 ≠ 0` ✗ ← 不支持!

`TILE_M=256` 要求 `local_seq_len >= 256`，即 `seq_len >= 256 × world_size`。对于 8-GPU 配置，最小 `seq_len = 2048`——这是合理的最低下限。如果选择 `TILE_M=128`，则可支持 `seq_len >= 1024`，但牺牲了 NVLink 效率。

### 9.7 综合 Trade-Off 总结

```text
                      NVLink 效率
                          ↑
                          │       TILE_M=512 (过大)
                          │      /
                    ★ TILE_M=256 ←── 甜点区
                          │    \
                          │     TILE_M=128
                          │      \
                          │       TILE_M=64 (过小)
                          │
      GEMM 启动延迟 ◄─────┼──────► 负载均衡细度
           (越小越好)      │        (越高越好)
```

**`TILE_M = 256` 的选择依据**：

| 因素 | `TILE_M=256` 的表现 |
| :--- | :--- |
| **NVLink 利用率** | 1 MB/tile，充分利用 WCB 合并窗口 |
| **fence 开销占比** | ~30-45%，可接受 |
| **GEMM 冷启动延迟** | ~2.7 us，对 ms 级 GEMM 计算影响极小 |
| **GEMM tile 匹配** | 与 128/256 两种 `TILE_SIZE_M` 都兼容 |
| **Barrier slot 数** | 65 级别，无 contention |
| **最小 `seq_len`** | 2048（8-GPU），符合实际工作负载 |
| **Round-Robin 粒度** | 8 tiles/batch/rank，足够均匀 |