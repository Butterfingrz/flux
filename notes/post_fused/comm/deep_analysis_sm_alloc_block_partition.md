# Post-Attention A2A 通信 Kernel — SM 分配与 Block 级任务划分深度分析

本文聚焦 Flux post-attention 融合 A2A+GEMM 算子中，**SM 资源如何在通信 kernel 与计算 kernel 之间划分**，以及**通信 kernel 内部如何将工作分配给各个 CTA block**。

---

## 一、背景与目标

在 Flux 的 post-attention 融合架构中，A2A 通信 kernel 和 O-projection GEMM kernel 在两条独立的 CUDA stream 上并发执行，通过 tile 级别的 barrier 实现细粒度的通信-计算重叠：

```
User Stream                              Compute Stream (高优先级)
────────────                             ─────────────────────────
  │                                        │
  ├─ A2A Kernel 启动 (占用 num_comm_sm 个 SM)
  │    push tile → barrier[slot]=1 ──────> wait_eq(barrier[slot], 1)
  │                                        TMA load → MMA compute
  │                                        │
  │                                    GEMM Kernel (占用其余 SM)
```

**SM 分配的核心目标**：让 A2A 和 GEMM 各自独占一组物理 SM，消除两者之间的资源争抢，使通信和计算能够真正并行。

**Block 级任务划分的核心目标**：在 `num_comm_sm` 个活跃 block 之间，高效且均衡地分配数据搬运工作，支持多 CTA 协同处理单个 tile 以提升大带宽场景的吞吐。

---

## 二、Host 端 SM 配置链 (Python → Host → Device)

`num_comm_sm` 从用户层 Python 调用一路传递到 device kernel，经历多次处理：

```
Python (num_comm_sm=-1, sm_margin=0)          ← 默认值
  │
  ▼
forward_impl(): num_comm_sm = world_size      ← -1 → world_size 转换
  │                                              [all_to_all_transpose_gemm_kernel.cc:516-517]
  │
  ├──→ A2A 路径:
  │    a2a_op.run(input, opt, 0, num_comm_sm, stream)    [行 560/562]
  │      └─ init_all2all_copy_param()                    [post_attn_all_to_all_transpose_op.cc:87]
  │           └─ copy_param_.num_comm_sm = round_down(num_comm_sm, sp_size_)   [行 137-140]
  │
  └──→ GEMM 路径:
       gemm_op.forward(..., sm_margin + num_comm_sm, ...)      [行 579]
         └─ hw_info.sm_count = total_sm - (sm_margin + num_comm_sm)
                                          [gemm_v3_post_attn_a2a_transpose_kernel.hpp:128-129]
```

### 2.1 Python Binding 默认值

**文件**: `src/pybind/a2a_transpose_gemm.cc:87-88`

```cpp
py::arg("num_comm_sm") = -1,
py::arg("sm_margin") = 0)
```

用户不指定时，`num_comm_sm = -1` 表示"使用默认"；`sm_margin = 0` 表示不额外预留 SM。

### 2.2 `forward_impl()` 默认值转换

**文件**: `src/a2a_transpose_gemm/ths_op/all_to_all_transpose_gemm_kernel.cc:516-519`

```cpp
if (num_comm_sm == -1) {
  num_comm_sm = this->world_size;
}
FLUX_CHECK(num_comm_sm > 0);
```

**默认语义**：通信 SM 数 = SP 组的 GPU 数（`world_size`），即每个目标 rank 分配一个 SM 来执行数据搬运。

### 2.3 `init_all2all_copy_param()` 对齐取整

**文件**: `src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.cc:137-141`

```cpp
if (num_comm_sm >= sp_size_)
  this->copy_param_.num_comm_sm = num_comm_sm / sp_size_ * sp_size_;
else
  this->copy_param_.num_comm_sm = num_comm_sm;
FLUX_CHECK(this->copy_param_.num_comm_sm > 0);
```

当 `num_comm_sm >= sp_size_` 时，向下取整到 `sp_size_` 的整数倍。这保证了后续 `num_comm_sm / world_size` 能得到整数，使每个 block group 大小相等。

### 2.4 GEMM 侧 SM 数量计算

**文件**: `src/a2a_transpose_gemm/ths_op/all_to_all_transpose_gemm_kernel.cc:579`

```cpp
sm_margin + num_comm_sm,   // 传给 GEMM 作为 sm_margin 参数
```

**文件**: `src/a2a_transpose_gemm/gemm_v3_post_attn_a2a_transpose_kernel.hpp:127-129`

```cpp
cutlass::KernelHardwareInfo hw_info{};
hw_info.sm_count =
    cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0) - args.sm_margin;
```

GEMM 的 persistent kernel 将自身限制在 `sm_count - sm_margin - num_comm_sm` 个 SM 上运行。

---

## 三、SM 分配公式

设设备总 SM 数为 $N_{total}$，则：

| 组件 | SM 数量 | 来源 |
|:---|:---|:---|
| **总计** | $N_{total}$ = `query_device_multiprocessor_count(0)` | CUTLASS API |
| **A2A 通信 kernel** | $N_{comm}$ = `num_comm_sm` | 用户配置或默认 `world_size` |
| **GEMM 计算 kernel** | $N_{total} - N_{margin} - N_{comm}$ | `hw_info.sm_count` |
| **预留** | $N_{margin}$ = `sm_margin` | 用户配置，默认 0 |

**约束**: $N_{comm} + N_{margin} < N_{total}$

---

## 四、"空 Block 占位" 策略

### 4.1 核心模式

三种 A2A kernel 变体共享同一种 "empty block" 启动策略。以 `post_attn_all2all_transpose_kernel` 为例（`post_attn_a2a_transpose_impls.cu:173-178`）：

```cpp
int32_t empty_blocks = gridDim.x - params.num_comm_sm;
if (blockIdx.x < empty_blocks)
  return;                                   // 前 (sm_count - num_comm_sm) 个 block 直接退出
int32_t bid = blockIdx.x - empty_blocks;    // 有效 block 编号从 0 开始
```

而 Host 端的 grid 大小设为**全部 SM 数**（`post_attn_a2a_transpose_impls.cu:430-435`）：

```cpp
int sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);
int32_t grid_size = sm_count;
// ...
post_attn_all2all_transpose_kernel<<<grid_size, kThreadsPerBlock, 0, stream>>>(params);
```

三种 kernel 均采用相同模式：
- `post_attn_all2all_transpose_kernel`（行 174-177）
- `post_attn_all2all_kernel`（行 279-282）
- `post_attn_all2all_dyn_seq_kernel`（行 391-394）

### 4.2 物理 SM 隔离原理

```
SM 编号:  0   1   2   ...  123  124  125  ...  131       (H100, sm_count=132)
          ├── GEMM persistent ──┤ ├──── A2A ────┤
          (124 SMs)                (8 SMs)

A2A grid: [block 0  block 1 ... block 123] [block 124 ... block 131]
           ← return immediately →            ← 实际工作 →
           (empty_blocks = 124)              (num_comm_sm = 8)
```

CUDA 的 block 调度器按 blockIdx 顺序将 block 分配到 SM。通过 launch `sm_count` 个 block：

- **低编号 SM**（0 ~ `sm_count - num_comm_sm - 1`）：被 A2A 的 empty block 占据，这些 block 立即退出，SM 立即可用于 GEMM
- **高编号 SM**（`sm_count - num_comm_sm` ~ `sm_count - 1`）：被 A2A 的 active block 占据，执行实际通信工作
- **GEMM kernel** 通过 `hw_info.sm_count = sm_count - sm_margin - num_comm_sm` 将自身限制在低编号 SM 上

两个 kernel 在物理 SM 上完全不重叠，消除了资源争抢。

### 4.3 与 Pre-Attention 方式的对比

Pre-attention 通信 kernel 采用不同的策略——直接以 `num_comm_sm` 作为 grid 大小：

```cpp
// pre_attn_qkv_pack_a2a_impls.cu:326
int32_t grid_size = params.num_comm_sm;    // 直接 launch
```

Post-attention 选择 empty-block 填充策略，提供了更强的 SM 隔离保证：即使 CUDA 调度器的 block→SM 映射有细微变化，empty block 也能确保活跃通信 block 被调度到高编号 SM。

---

## 五、Block 级任务划分：两种 Regime

通信 kernel 根据 `num_comm_sm` 与 `world_size` 的关系，在两种工作分配策略之间切换。

### 5.1 Transpose Kernel 的两种 Regime

**文件**: `post_attn_a2a_transpose_impls.cu:186-200`

```cpp
if (params.num_comm_sm > params.world_size) {       // Regime A: 多 CTA 协同
    const int32_t block_per_tile = params.num_comm_sm / params.world_size;
    for (int32_t i = bid / block_per_tile; i < total_tiles; i += params.world_size) {
      auto tile_info = get_tile_info(i, params);
      push_tile_to_dst<Element, ElementVec>(bid, block_per_tile, tile_info, params);
    }
} else {                                            // Regime B: 单 CTA 独立
    for (int32_t i = bid; i < total_tiles; i += params.num_comm_sm) {
      auto tile_info = get_tile_info(i, params);
      push_tile_to_dst<Element, ElementVec>(bid, 1, tile_info, params);
    }
}
```

**注意边界条件**：使用 `>` (严格大于)，因此当 `num_comm_sm == world_size` 时走 **Regime B**。

| | Regime A: Multi-CTA | Regime B: Single-CTA |
|:---|:---|:---|
| **条件** | `num_comm_sm > world_size` | `num_comm_sm <= world_size` |
| **block_per_tile** | `num_comm_sm / world_size` | 1 |
| **Tile 起始** | `bid / block_per_tile` | `bid` |
| **Tile 步进** | `i += world_size` | `i += num_comm_sm` |
| **每组线程数** | `block_per_tile × 1024` | 1024 |

#### Regime A 的 NVLink 亲和性

由于 `get_tile_info()` 中 `dst_rank = tile_idx_seq % world_size` 采用 round-robin 交错，步进 `world_size` 意味着**同一个 block group 始终写往同一个 dst_rank**。这提供了 NVLink 路由亲和性——同一组线程反复写同一条 NVLink 链路，避免了路由切换开销。

#### Regime A 数值示例 (num_comm_sm=16, world_size=8)

```
block_per_tile = 16 / 8 = 2

Group 0 (bid 0, 1): → tiles 0, 8, 16, ...  → 始终写往 dst_rank 0
Group 1 (bid 2, 3): → tiles 1, 9, 17, ...  → 始终写往 dst_rank 1
Group 2 (bid 4, 5): → tiles 2, 10, 18, ... → 始终写往 dst_rank 2
...
Group 7 (bid 14,15): → tiles 7, 15, 23, ... → 始终写往 dst_rank 7
```

#### Regime B 数值示例 (num_comm_sm=8, world_size=8，默认配置)

```
block_per_tile = 1

bid 0: tiles 0, 8, 16, ...   (交替写往不同 dst_rank)
bid 1: tiles 1, 9, 17, ...
bid 2: tiles 2, 10, 18, ...
...
bid 7: tiles 7, 15, 23, ...
```

### 5.2 Non-Transpose Kernel 的两种 Regime

**文件**: `post_attn_a2a_transpose_impls.cu:289-301`

```cpp
if (params.num_comm_sm < params.world_size) {        // Regime B: 一个 block 负责多个 rank
    for (int32_t r = bid; r < params.world_size; r += params.num_comm_sm) {
      post_attn_all2all_tile_comm<Element, kAligned, kSkipBarrier>(params, bid, r, 1);
    }
} else {                                             // Regime A: 多个 block 负责一个 rank
    int32_t num_block_per_group = params.num_comm_sm / params.world_size;
    int32_t remote_rank = bid / num_block_per_group;
    if (bid < params.world_size * num_block_per_group) {
      post_attn_all2all_tile_comm<Element, kAligned, kSkipBarrier>(
          params, bid, remote_rank, num_block_per_group);
    }
}
```

**注意边界条件**：使用 `<` (严格小于)，因此当 `num_comm_sm == world_size` 时走 **Regime A**（`num_block_per_group = 1`）。

| | Regime A: Rank-per-Group | Regime B: Multi-Rank-per-Block |
|:---|:---|:---|
| **条件** | `num_comm_sm >= world_size` | `num_comm_sm < world_size` |
| **工作分配** | `remote_rank = bid / num_block_per_group` | `r += num_comm_sm` 遍历多个 rank |
| **num_block_per_group** | `num_comm_sm / world_size` | 1 |
| **Tile 遍历** | 该 rank 的全部 tile 顺序遍历 | 每个 rank 的全部 tile 顺序遍历 |

**与 transpose kernel 的关键差异**：non-transpose kernel **直接按 remote_rank 分组**，每个 group 负责一个固定的 remote_rank，然后在该 rank 内顺序遍历所有 tile。而 transpose kernel 则通过 `get_tile_info()` 的 round-robin 隐式完成 rank 分配。

#### Leftover Block 保护

行 296：`if (bid < params.world_size * num_block_per_group)` 用于防止当 `num_comm_sm` 不是 `world_size` 整数倍时，多余的 block 越界访问。经过 `init_all2all_copy_param()` 的取整处理后，正常情况下不会触发，但作为安全保护仍然存在。

### 5.3 `dyn_seq_kernel` 的分支逻辑

`post_attn_all2all_dyn_seq_kernel`（行 402-413）与 `post_attn_all2all_kernel` 采用完全相同的分支结构，唯一区别在于调用 `post_attn_all2all_dyn_tile_comm()` 代替 `post_attn_all2all_tile_comm()`，后者支持非均匀 seq 分布。

### 5.4 边界条件差异总结

当 `num_comm_sm == world_size`（默认配置）时：

| Kernel 变体 | 分支 | block_per_tile | 效果 |
|:---|:---|:---|:---|
| `transpose_kernel` | `else` (Regime B) | 1 | 每 block 独立处理 tile，stride = num_comm_sm |
| `all2all_kernel` | `else` (Regime A) | num_block_per_group = 1 | 每 block 对应 1 个 remote_rank |
| `dyn_seq_kernel` | `else` (Regime A) | num_block_per_group = 1 | 每 block 对应 1 个 remote_rank |

三者在默认配置下，实际行为等价：**每个 block 负责一个 dst_rank 的全部数据搬运**。

---

## 六、多 CTA 协同搬运机制

当 `num_comm_sm > world_size`（即 `block_per_tile > 1`）时，多个 CTA block 需要协同处理同一个 tile 的数据。

### 6.1 `push_tile_to_dst()` 中的协同 (行 93-151)

```cpp
const int32_t group_id = bid % block_per_tile;                    // 组内编号
const int32_t num_threads_group = block_per_tile * blockDim.x;    // 组总线程数

for (int32_t i = group_id * blockDim.x + threadIdx.x; i < nelems; i += num_threads_group) {
    // ... 处理第 i 个向量化元素
}
```

**线程编号方案**：

```
Group (block_per_tile = 2, blockDim.x = 1024):

Block A (group_id=0):  线程 0,    1,    2,    ..., 1023
Block B (group_id=1):  线程 1024, 1025, 1026, ..., 2047

总线程数 = 2048，stride = 2048
```

- 每个线程通过 `group_id * blockDim.x + threadIdx.x` 获得全局唯一 ID
- 全组 `num_threads_group` 个线程以 stride 方式并行处理 tile 内的所有向量化元素

### 6.2 `post_attn_all2all_tile_comm()` 中的协同 (行 203-273)

```cpp
int32_t num_threads = blockDim.x * num_block_per_group;                          // 行 239
int32_t tid_in_group = thread_id + bid % num_block_per_group * blockDim.x;       // 行 240

for (int32_t t = tid_in_group; t < num_elems; t += num_threads) {
    auto coord = idx2crd(t, tile_shape);
    // ... CuTe 布局感知的元素拷贝
}
```

与 `push_tile_to_dst()` 原理相同，但使用 CuTe 的 `idx2crd` 进行布局感知的坐标映射，而非手动的取模/除法。

### 6.3 每组工作量分析

一个 tile 内的总向量化元素数（以 `push_tile_to_dst` 为例）：

```
nelems = vec_head_dim × local_nheads × tile_seq_len
```

其中 `vec_head_dim = head_dim / 8`（当 aligned 时，`uint4 = 128 bit = 8 × BF16`）。

**典型规模**（LLaMA-65B, world_size=8）：
- `head_dim = 128` → `vec_head_dim = 16`
- `local_nheads = 64 / 8 = 8`
- `TILE_M = 256` → `tile_seq_len = 256`
- `nelems = 16 × 8 × 256 = 32768`

每个线程处理 `nelems / num_threads_group` 个元素：
- 单 CTA（1024 线程）：32768 / 1024 = **32 次**迭代
- 双 CTA（2048 线程）：32768 / 2048 = **16 次**迭代

---

## 七、Barrier 计数与 Multi-CTA 配合

### 7.1 完成计数协议

每个目标 tile 的数据由**所有 source rank** 共同贡献（每个 rank 贡献 `local_nheads` 个 head），且每个 rank 可能用 `block_per_tile` 个 CTA 协同搬运。Barrier 的完成计数必须适配这个 multi-source × multi-CTA 的结构。

**`push_tile_to_dst()` 中的 barrier 协议**（行 136-150）：

```cpp
__syncthreads();                                    // (1) CTA 内同步

if (threadIdx.x == 0) {
    asm volatile("fence.acq_rel.sys;\n");           // (2) 系统级 fence
    int32_t rank_cnt = atomicAdd_system(dst_barrier, -1);    // (3) 原子递减
    if (rank_cnt - 1 == -1 * world_size * block_per_tile) {  // (4) 最后一个完成者
        asm volatile("st.global.release.sys.b32 [%0], 1;\n" : : "l"(dst_barrier));
    }
}
```

**`post_attn_all2all_tile_comm()` 中的 barrier 协议**（行 259-270）：

```cpp
if (rank_cnt - 1 == -1 * params.world_size * num_block_per_group) {
    // 最后一个完成者发布 release 信号
}
```

### 7.2 状态转换图

```
             所有 rank × 所有 block 共 W×B 个贡献者

barrier 值:  0 → -1 → -2 → -3 → ... → -(W×B) → 1
             ↑    ↑    ↑    ↑           ↑        ↑
           初始  第1个 第2个 第3个  ...  最后一个  release
                 完成  完成  完成        完成者
                                       写 1

其中 W = world_size, B = block_per_tile (或 num_block_per_group)
```

**为什么不从正数往下递减到 0？**

Barrier 初始值为 0（通过 `barrier_buffer_.zero_()` 重置，行 417）。使用负数递减使得最终检查 `rank_cnt - 1 == -W*B` 能精确判断"我是否是最后一个完成者"。只有最后一个完成者将 barrier 从 `-(W*B)` 改写为 `1`，作为 GEMM 消费侧的就绪信号。

### 7.3 与 GEMM 的衔接

GEMM consumer 通过 `SystemBarrier::wait_eq` 等待 barrier 变为 1：

```cpp
// sm90_consumer_gemm_tma_warpspecialized_cooperative.hpp:538-543
if (data_chunk_id_start == data_chunk_id_end) {
    SystemBarrier::wait_eq(params.ptr_barrier, thread_idx, data_chunk_id_end, 1);
} else {
    for (int id = data_chunk_id_start; id <= data_chunk_id_end; ++id) {
      SystemBarrier::wait_eq(params.ptr_barrier, thread_idx, id, 1);
    }
}
```

`SystemBarrier::wait_eq` 内部使用 `ld.global.acquire.sys` 读取 barrier 值，与 A2A 侧的 `st.release.sys` 形成完整的 release-acquire pair。

---

## 八、`num_comm_sm` 对齐取整

**文件**: `post_attn_all_to_all_transpose_op.cc:137-140`

```cpp
if (num_comm_sm >= sp_size_)
  this->copy_param_.num_comm_sm = num_comm_sm / sp_size_ * sp_size_;
else
  this->copy_param_.num_comm_sm = num_comm_sm;
```

### 8.1 为什么需要取整

`block_per_tile = num_comm_sm / world_size`（整数除法）。如果 `num_comm_sm` 不是 `world_size` 的倍数：

- `block_per_tile` 的计算会丢失余数
- 部分 block 无法被归入任何 group
- Non-transpose kernel 的 `bid < world_size * num_block_per_group` 保护会让这些 block 空转

取整确保 `num_comm_sm / world_size` 是精确整数，所有 block group 大小相等。

### 8.2 取整示例

| 用户输入 | `world_size` | 取整后 | `block_per_tile` |
|:---|:---|:---|:---|
| 8 | 8 | 8 | 1 |
| 10 | 8 | 8 | 1 |
| 16 | 8 | 16 | 2 |
| 18 | 8 | 16 | 2 |
| 4 | 8 | 4（不取整） | N/A（Regime B） |

---

## 九、m_per_barrier: A2A 与 GEMM 的粒度桥接

### 9.1 A2A 侧的 Tile 粒度

```cpp
// post_attn_all_to_all_transpose_op.cc:40
constexpr int kTileM = 256;

// post_attn_all_to_all_transpose_op.cc:136
this->copy_param_.TILE_M = kTileM;
```

A2A kernel 按 `TILE_M = 256` 行为单位搬运数据，每完成一个 tile 发布一个 barrier。

### 9.2 传递给 GEMM

```cpp
// post_attn_all_to_all_transpose_op.h:84-87
int32_t m_per_barrier() {
  return this->copy_param_.TILE_M;   // = 256
}

// all_to_all_transpose_gemm_kernel.cc:578
a2a_op.m_per_barrier(),              // 传给 GEMM 的 m_per_barrier 参数
```

### 9.3 GEMM 侧的对齐

GEMM consumer 使用 `m_per_data_chunk` 计算 barrier slot 编号：

```cpp
// sm90_consumer_gemm_tma_warpspecialized_cooperative.hpp:504-507
const int data_chunk_id_start =
    work_tile_info.M_idx * params.TILE_SIZE_M / params.m_per_data_chunk;
int data_chunk_id_end = chunk_m_end / params.m_per_data_chunk;
```

**关键等式**：
```
A2A: barrier_slot = bs_idx * num_tiles_per_local_seq + local_seq_tile_idx
                  = M_offset / TILE_M       （因为 M = bs * local_seq_len）

GEMM: data_chunk_id = M_offset / m_per_data_chunk

当 m_per_data_chunk = TILE_M = 256 时：barrier_slot == data_chunk_id
```

如果 GEMM 的 `TILE_SIZE_M` 小于 256，一个 GEMM tile 只跨越一个 barrier chunk，只需一次 `wait_eq`。如果 GEMM 的 `TILE_SIZE_M` 跨越多个 chunk，则需要 range-wait 所有覆盖的 chunk（行 541-542 的循环）。

### 9.4 `gemm_only()` 的不同 m_per_barrier

当仅执行 GEMM（无 A2A）时（`all_to_all_transpose_gemm_kernel.cc:479`）：

```cpp
int32_t m_per_barrier = (M + this->sp_size - 1) / this->sp_size;
```

此时没有 A2A kernel 以 256 行粒度产出数据，因此 barrier 粒度改为按 rank 均分 M 维度。

---

## 十、数值示例 (H100)

### 10.1 示例 1：默认配置 (world_size=8)

```
sm_count = 132, num_comm_sm = 8 (默认 = world_size), sm_margin = 0

A2A Kernel:
  grid_size = 132
  empty_blocks = 132 - 8 = 124     (blocks 0~123 立即退出)
  active blocks = 8                 (blocks 124~131 工作)
  bid 范围: 0~7

  Transpose kernel → Regime B (8 == 8, 走 else):
    block_per_tile = 1
    bid 0: tiles 0, 8, 16, ...
    bid 7: tiles 7, 15, 23, ...

  All2All kernel → Regime A (8 >= 8, 走 else):
    num_block_per_group = 1
    bid 0 → remote_rank 0, 处理该 rank 全部 tile
    bid 7 → remote_rank 7, 处理该 rank 全部 tile

GEMM Kernel:
  hw_info.sm_count = 132 - 0 - 8 = 124

Barrier 总计数 (每 tile): 8 × 1 = 8 (所有 rank 各 1 个 block)
```

### 10.2 示例 2：增大通信 SM (num_comm_sm=16)

```
sm_count = 132, num_comm_sm = 16, sm_margin = 0

A2A Kernel:
  grid_size = 132
  empty_blocks = 132 - 16 = 116    (blocks 0~115 立即退出)
  active blocks = 16                (blocks 116~131 工作)
  bid 范围: 0~15

  Transpose kernel → Regime A (16 > 8):
    block_per_tile = 16 / 8 = 2
    Group 0 (bid 0,1):  tiles 0, 8, 16, ... → dst_rank 0
    Group 1 (bid 2,3):  tiles 1, 9, 17, ... → dst_rank 1
    ...
    Group 7 (bid 14,15): tiles 7, 15, 23, ... → dst_rank 7
    每组线程: 2 × 1024 = 2048

  All2All kernel → Regime A (16 >= 8):
    num_block_per_group = 2
    bid 0,1  → remote_rank 0
    bid 2,3  → remote_rank 1
    ...
    bid 14,15 → remote_rank 7

GEMM Kernel:
  hw_info.sm_count = 132 - 0 - 16 = 116

Barrier 总计数 (每 tile): 8 × 2 = 16
```

### 10.3 示例 3：减小通信 SM (num_comm_sm=4)

```
sm_count = 132, num_comm_sm = 4, sm_margin = 0

A2A Kernel:
  grid_size = 132
  empty_blocks = 132 - 4 = 128
  active blocks = 4
  bid 范围: 0~3

  Transpose kernel → Regime B (4 <= 8):
    block_per_tile = 1
    bid 0: tiles 0, 4, 8, 12, ...   (交替写不同 dst_rank)
    bid 1: tiles 1, 5, 9, 13, ...
    bid 2: tiles 2, 6, 10, 14, ...
    bid 3: tiles 3, 7, 11, 15, ...

  All2All kernel → Regime B (4 < 8):
    bid 0 → ranks 0, 4  (两个 rank 依次处理)
    bid 1 → ranks 1, 5
    bid 2 → ranks 2, 6
    bid 3 → ranks 3, 7

GEMM Kernel:
  hw_info.sm_count = 132 - 0 - 4 = 128

Barrier 总计数 (每 tile): 8 × 1 = 8
通信完成延迟: 增加（更少 SM 搬运同等数据量）
计算吞吐: 增加（更多 SM 执行 GEMM）
```

---

## 十一、设计哲学总结

### 11.1 为什么默认 `num_comm_sm = world_size`

通信 kernel 的瓶颈是 **NVLink 带宽**而非 SM 的计算能力。每个 SM 执行的是简单的 `load → store` 操作，单个 SM 发出的内存请求就足以填满一条 NVLink 链路的带宽。因此：

- 默认 1 个 SM 对应 1 个 dst_rank，刚好匹配 NVLink 链路数
- 增加更多通信 SM 不会显著提升通信速度（NVLink 带宽是瓶颈）
- 但会减少 GEMM 可用的 SM 数，降低计算吞吐
- **最优平衡点**通常在 `num_comm_sm ≈ world_size` 附近

### 11.2 为什么用 Empty-Block 填充策略

直接 launch `num_comm_sm` 个 block 的问题在于：CUDA 的 block→SM 映射是非确定性的。如果通信 block 被调度到与 GEMM block 相同的 SM，两者会时分复用（time-share）该 SM，降低两者的性能。

Empty-block 策略的优势：
- **确定性隔离**：通过填满所有 SM，确保活跃通信 block 被调度到特定 SM
- **零开销**：empty block 仅执行一次 `if + return`，在第一个 warp 调度周期就退出
- **与 GEMM persistent kernel 配合**：GEMM 通过 `hw_info.sm_count` 限制 block 数，两者的 SM 范围互补

### 11.3 通信-计算重叠的最小粒度约束

`kTileM = 256` 决定了重叠的最小粒度：
- A2A 每完成 256 行就发布一个 barrier
- GEMM 每需要 256 行就检查一次 barrier
- 减小 `kTileM` 可提升重叠粒度但增加 barrier 开销
- 增大 `kTileM` 可减少 barrier 开销但降低重叠效果
- `256` 是在 H100 上针对典型 LLM 工作负载的经验最优值

---

## 十二、关键源文件索引

| 代码文件 | 在系统中的角色 | 关键行号 |
|:---|:---|:---|
| `src/pybind/a2a_transpose_gemm.cc` | Python binding 默认值 | 87-88 |
| `src/a2a_transpose_gemm/ths_op/all_to_all_transpose_gemm_kernel.cc` | Host 主编排：`forward_impl`、SM 分配、GEMM sm_margin | 516-519, 579 |
| `src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.cc` | `init_all2all_copy_param`、对齐取整、`kTileM` 常量 | 40, 136-141 |
| `src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.h` | `m_per_barrier()` 方法 | 84-87 |
| `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu` | **Device kernel 核心**：empty-block、两种 regime、多 CTA 协同、barrier 协议 | 174-200, 279-301, 391-413, 424-453 |
| `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.hpp` | `PostAttnAll2AllParams` 结构体 | 23-41 |
| `src/a2a_transpose_gemm/gemm_v3_post_attn_a2a_transpose_kernel.hpp` | GEMM `hw_info.sm_count` 计算 | 127-129 |
| `src/a2a_transpose_gemm/sm90_consumer_gemm_tma_warpspecialized_cooperative.hpp` | GEMM barrier `wait_eq` 逻辑 | 504-507, 538-543 |
| `src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu` | Pre-attn grid_size 对比 | 326 |
