# GQA (PackQKV) 与 MHA (A2ATranspose) 通信 Kernel 的 Pull 模式对比分析

本文对比分析 `pre_attn_qkv_pack_a2a_impls.cu`（GQA PackQKV 路径）和 `pre_attn_a2a_transpose_impls.cu`（MHA A2ATranspose 路径）中 `get_tile_info()` 与 `pull_tile_to_local()` 两个核心函数在写法和索引方式上的差异。

---

## 一、`get_tile_info()` 对比

### 1.1 核心区别一：Tile 维度定义空间不同

**MHA (`pre_attn_a2a_transpose_impls.cu:170-191`)**：Tile 在 **N 轴像素空间** 定义

```cpp
// TILE_N 是 N 轴像素数 (>=512, head_dim 对齐), 不是 head 个数
const int32_t num_tiles_n = ceil_div(param.local_nheads * param.head_dim, param.TILE_N);
// ...
const int32_t n_begin = n_idx * param.TILE_N;            // 像素偏移
const int32_t nh_begin = n_begin / param.head_dim;       // 像素 → head 索引（事后转换）
const int32_t head_per_tile = param.TILE_N / param.head_dim;
const int32_t nh_end = nh_begin + head_per_tile >= param.local_nheads
                        ? param.local_nheads : nh_begin + head_per_tile;
```

**GQA PackQKV (`pre_attn_qkv_pack_a2a_impls.cu:236-263`)**：Tile 在 **head 计数空间** 定义

```cpp
// TILE_NH=4 是 head 个数, local_nheads = q + k + v (三者之和)
const int32_t num_tiles_nh = ceil_div(local_nheads, params.TILE_NH);
// ...
const int32_t minor_begin = minor_idx * params.TILE_NH;   // 直接是 head 索引
const int32_t nh_begin = minor_begin;
const int32_t nh_end = nh_begin + params.TILE_NH >= local_nheads
                        ? local_nheads : nh_begin + params.TILE_NH;
```

**原因**：MHA 中所有 head 等价，可以按 N 轴像素对齐切 tile（要求 `TILE_N % head_dim == 0`）。GQA 中 Q/K/V head 语义不同，必须按 head 粒度切 tile，否则一个 tile 内的元素可能横跨 Q 和 K 的边界，导致输出 stride 不一致。

### 1.2 核心区别二：Seq 长度模型不同

**MHA**：假设各 rank seq 长度均等

```cpp
const int32_t offset_seq = remote_rank * param.local_seq_len;  // 均分
```

**GQA PackQKV**：支持各 rank seq 长度不等

```cpp
const int32_t local_seq_len_remote_rank =
    params.cusum_seq_lens[remote_rank + 1] - params.cusum_seq_lens[remote_rank];
// ...
const int32_t offset_seq = params.cusum_seq_lens[remote_rank];  // 前缀和
```

这意味着 PackQKV 路径的 `num_tiles_per_bs` 是 **per-remote-rank 变化的**（不同 rank 的 local_seq 不同，tile 数不同），而 MHA 路径所有 rank 的 tile 数相同。

### 1.3 核心区别三：Tile 遍历顺序

**MHA**：seq-major（外层 seq, 内层 N-pixel）

```cpp
const int32_t seq_idx = tile_idx / num_tiles_n;   // seq 是高维
const int32_t n_idx = tile_idx % num_tiles_n;     // N 是低维
```

**GQA PackQKV**：也是 seq-major，但命名更清晰

```cpp
const int32_t major_idx = linear_tile_idx / num_tiles_nh;   // seq (major)
const int32_t minor_idx = linear_tile_idx - major_idx * num_tiles_nh;  // nh (minor)
```

两者都是 seq-major 遍历，这有利于 barrier 等待的效率：先遍历同一 seq 段内的所有 head tile，当 GEMM 沿 M 方向产出 tile 时，同一 M 段的多个通信 tile 可以连续消费。

---

## 二、`pull_tile_to_local()` 对比

### 2.1 区别一：输出目标——单 tensor vs 三路分拆

**MHA**：单一输出，布局 `[bs, local_nheads, seq_len, head_dim]`（**head-major**）

```cpp
ElementVec *vec_output_ptr = (ElementVec *)param.output_ptr
                           + bs_idx * local_seq_len * vec_hidden_dim;
// ...
const int32_t out_offset = out_nh_idx * seq_len * vec_head_dim
                         + out_seq_idx * vec_head_dim + hd_idx;
```

**GQA PackQKV**：三个独立输出，各自布局 `[bs, seq_len, local_x_nheads, head_dim]`（**seq-major**）

```cpp
ElementVec *vec_q_ptr = (ElementVec *)params.q_ptr
                      + bs_idx * seq_len * local_q_nheads * vec_head_dim;
ElementVec *vec_k_ptr = (ElementVec *)params.k_ptr
                      + bs_idx * seq_len * local_k_nheads * vec_head_dim;
ElementVec *vec_v_ptr = (ElementVec *)params.v_ptr
                      + bs_idx * seq_len * local_v_nheads * vec_head_dim;
// ...
// 每个线程根据 head 类型选择目标
vec_output_ptr = is_q_head ? vec_q_ptr : (is_k_head ? vec_k_ptr : vec_v_ptr);
out_seq_stride = local_out_nheads * vec_head_dim;  // 不同 Q/K/V 的 stride 不同!
const int32_t out_offset = out_seq_idx * out_seq_stride + out_nh_idx * vec_head_dim + hd_idx;
```

**这是最关键的区别**：

| 方面 | MHA | GQA PackQKV |
|------|-----|-------------|
| 输出 tensor 数量 | 1 | 3 (Q, K, V) |
| 输出内存布局 | `[bs, nh, seq, hd]` head-major | `[bs, seq, nh, hd]` seq-major |
| 输出 stride | 所有元素相同 (`seq_len * vec_head_dim`) | 随 Q/K/V 变化 (Q: `local_q*hd`, K: `local_k*hd`) |
| 指针选择 | 无条件 | per-element 三路分支 |

### 2.2 区别二：输入 head 索引映射

**MHA**：线性平移，一步到位

```cpp
const int32_t input_nh_idx = out_nh_idx + rank * local_nheads;
```

所有 head 等价，直接加 `rank * local_nheads` 即得全局 head 索引。

**GQA PackQKV**：分段映射，需判断 Q/K/V 类别

```cpp
int32_t local_out_nheads =
    is_q_head ? local_q_nheads : (is_k_head ? local_k_nheads : local_v_nheads);
int32_t local_nheads_offset =
    is_q_head ? 0 : (is_k_head ? local_q_nheads : local_q_nheads + local_k_nheads);

out_nh_idx = linear_out_nh_idx - local_nheads_offset;   // 组内偏移
input_nh_idx = out_nh_idx + rank * local_out_nheads + local_nheads_offset * world_size;
```

用具体数字说明（4 ranks, Q=8, K=2, V=2, rank=1）：

```
GEMM N 轴 head 排列:
[Q_r0(0-7) Q_r1(8-15) Q_r2(16-23) Q_r3(24-31)] [K_r0(32-33) K_r1(34-35) K_r2(36-37) K_r3(38-39)] [V_r0(40-41) ...]

MHA 的映射 (假设 local_nheads=12):
  nh=0 → input_nh = 0 + 1*12 = 12    // 简单

PackQKV 的映射:
  nh=0  (Q head 0) → out_nh=0, input_nh = 0 + 1*8 + 0*4 = 8     // rank1 的 Q 区
  nh=8  (K head 0) → out_nh=0, input_nh = 0 + 1*2 + 8*4 = 34    // rank1 的 K 区
  nh=10 (V head 0) → out_nh=0, input_nh = 0 + 1*2 + 10*4 = 42   // rank1 的 V 区
```

MHA 的 12 个 head 在 N 轴上是连续的 `[12..23]`，而 PackQKV 的 12 个 head 分散在三个不连续区域 `[8..15], [34..35], [42..43]`。

### 2.3 区别三：Seq 索引转换

**MHA**：取模运算（均分假设）

```cpp
const int32_t input_seq_idx = out_seq_idx % local_seq_len;
```

**GQA PackQKV**：减法运算（前缀和查表）

```cpp
const int32_t input_seq_idx = out_seq_idx - seq_len_offset_remote_rank;
// 其中 seq_len_offset_remote_rank = params.cusum_seq_lens[remote_rank]
```

取模和减法在均分情况下数学等价（`(offset + x) % len == x`），但减法形式能正确处理不等长的情况。

### 2.4 区别四：Barrier 等待的条件化

**MHA**：无条件等待，always inline

```cpp
void pull_tile_to_local(...) {
    wait_ready(remote_rank, tile_info, param);   // 必须等
    // ... 搬运数据
}
```

**GQA PackQKV**：通过模板参数可跳过 barrier

```cpp
template <typename Element, typename ElementVec, bool kSkipBarrier>
void pull_tile_to_local(...) {
    if constexpr (!kSkipBarrier) {
        wait_ready(remote_rank, tile_info, params);  // 可选跳过
    }
    // ... 搬运数据
}
```

这支持了 `qkv_pack_a2a()` 独立 API——当 GEMM 已经在外部完成时，数据已全部就绪，无需等 barrier。

### 2.5 区别五：Kernel 级别的工作分配策略

**MHA**：要求 `num_comm_sm % world_size == 0`，只有一种分配策略

```cpp
// 简单均分
int32_t num_block_per_group = param.NUM_COMM_SM / param.world_size;
int32_t group_id = blockIdx.x % num_block_per_group;
int32_t remote_rank = blockIdx.x / num_block_per_group;
```

**GQA PackQKV**：支持两种策略，处理 SM 数少于 `world_size` 的情况

```cpp
if (params.num_comm_sm >= params.world_size) {
    // 策略1：与 MHA 相同，每个 rank 分配多个 block
} else {
    // 策略2：每个 block 轮流服务多个 remote rank
    // round-robin 遍历，先完成各 rank 的第 i 个 tile，再做第 i+1 个
    for (int i = 0; i < max_num_tiles; i++) {
        for (int remote_rank = blockIdx.x; remote_rank < world_size;
             remote_rank += num_comm_sm) { ... }
    }
}
```

策略2的内外循环顺序（先 tile_idx、再 rank）确保了**跨 rank 的公平性**：不会出现一个 block 把某个 rank 的所有 tile 做完后才开始另一个 rank，而是交错处理，减少尾部延迟。

### 2.6 区别六：`wait_ready()` 中的 N 轴坐标映射

**MHA**：直接线性映射

```cpp
int32_t producer_n_begin = (nh_begin + rank * local_nheads) * head_dim;
int32_t producer_n_end = (nh_end + rank * local_nheads) * head_dim;
```

**GQA PackQKV**：需要通过 `linear_out_nh_idx_to_input_nh_idx()` 做分段映射

```cpp
int32_t input_nh_begin = linear_out_nh_idx_to_input_nh_idx(
    tile_info.nh_begin, local_q_nheads, local_k_nheads, local_v_nheads, rank, world_size);
int32_t input_nh_end = linear_out_nh_idx_to_input_nh_idx(
    tile_info.nh_end, ...);
int32_t producer_n_begin = input_nh_begin * head_dim;
int32_t producer_n_end = input_nh_end * head_dim;
```

**这里存在一个微妙的正确性依赖**：`TILE_NH` 的选择必须保证一个 tile 内的 head 不跨越 Q→K 或 K→V 的边界，否则 `input_nh_begin` 和 `input_nh_end` 对应的 N 轴区间将**不连续**，导致轮询的 barrier 矩形不正确。实际中 `TILE_NH=4` 且 `local_q_nheads`、`local_k_nheads`、`local_v_nheads` 通常是 4 的倍数（GQA 常见配置如 Q=32/K=8/V=8 per rank），所以这个约束自然成立。但如果配置不满足此条件，barrier 等待逻辑会出错。

---

## 三、总结：设计差异的根本原因

| 根本原因 | MHA 的简化 | GQA PackQKV 的复杂性 |
|----------|-----------|---------------------|
| Head 等价性 | 所有 head 等价，N 轴连续映射 | Q/K/V head 语义不同，N 轴分三段不连续 |
| 输出目标 | 单一 tensor，统一 stride | 三个 tensor，各自 stride 不同 |
| Seq 分区 | 均分，取模即可 | 不等长，需前缀和 |
| Head 数量 | 统一 `local_nheads` | 三组独立数量 `q/k/v_nheads` |

PackQKV 路径本质上是在通信 kernel 内部做了一次 **scatter write**：同一个通信 tile 内的元素可能写入三个不同的目标 tensor（Q/K/V），每个目标有不同的 base pointer、stride 和 head 数量。这种 per-element 的分支判断是 GQA 支持的代价，也是它比 MHA 路径更复杂的根本原因。

---

## 四、关键文件路径

| 文件 | 职责 |
|------|------|
| `src/gemm_a2a_transpose/pre_attn_a2a_transpose_impls.cu` | MHA 通信 kernel (标准 A2ATranspose) |
| `src/gemm_a2a_transpose/pre_attn_a2a_transpose_impls.hpp` | MHA 参数结构 `PreAttnAll2AllTransposeParam` |
| `src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu` | GQA 通信 kernel (PackQKV) |
| `src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.hpp` | GQA 参数结构 `PreAttnQKVPackA2AParams` |
| `src/gemm_a2a_transpose/sm90_evt.hpp` | GEMM epilogue barrier flag 写入 (两路径共用) |
| `src/gemm_a2a_transpose/ths_op/gemm_all2all_transpose.cc` | Host 端编排，根据模式选择调用哪个通信 kernel |
