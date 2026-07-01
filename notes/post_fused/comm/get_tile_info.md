# `get_tile_info` 在 Ulysses Post-Attn All-to-All 路径中的写法与功能分析

## 1. 先给结论

`src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu` 中 153 行定义的 `get_tile_info`，本质上是一个**线性 tile 编号反解器**。

它本身**不执行数据搬运**，也**不直接计算最终读写地址**，它做的事情只有一件：

- 把 kernel 里的线性 `tile_idx`
- 还原成当前 CTA 需要处理的逻辑 tile
- 即 `{bs_idx, seq_begin, seq_end}`

也就是说，它是在回答这个问题：

> “当前这个 CTA 正在处理的是第几个 batch、要发往哪个目标 rank 的哪一段 sequence tile？”

这个函数服务的算子语义是：

- 输入布局：`[bs, local_nheads, seq_len, head_dim]`
- 输出布局：`[bs, local_seq_len, nheads, head_dim]`

在 Python 侧，后两维通常进一步合并理解成：

- `a2a_transpose_output: [bs, local_seq, hidden_dim]`

可参考：

- `python/flux/cpp_mod.pyi:557`
- `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu:421`

函数定义位置：

- `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu:153`

---

## 2. 函数原始实现

```cpp
__device__ __forceinline__ AttnAll2AllTileInfo
get_tile_info(int32_t tile_idx, const PostAttnAll2AllParams &params) {
  int32_t local_seq_len = params.seq_len / params.world_size;
  int32_t num_tiles_per_local_seq = (local_seq_len + params.TILE_M - 1) / params.TILE_M;
  int32_t num_tiles_per_seq = num_tiles_per_local_seq * params.world_size;

  int32_t bs_idx = tile_idx / num_tiles_per_seq;
  int32_t tile_idx_seq = tile_idx % num_tiles_per_seq;
  int32_t dst_rank = tile_idx_seq % params.world_size;

  int32_t seq_begin = tile_idx_seq / params.world_size * params.TILE_M + dst_rank * local_seq_len;
  int32_t seq_end =
      seq_begin + params.TILE_M >= params.seq_len ? params.seq_len : seq_begin + params.TILE_M;
  return {bs_idx, seq_begin, seq_end};
}
```

返回结构体是：

```cpp
struct AttnAll2AllTileInfo {
  int32_t bs_idx;
  int32_t seq_begin;
  int32_t seq_end;
};
```

也就是说，这个路径里的 tile 信息只关心三件事：

- 这个 tile 属于哪个 batch
- 这个 tile 覆盖哪一段全局 sequence
- 这段 sequence 的结束位置在哪里

它**没有** `nh_begin / nh_end`，这是这个函数设计里一个很关键的点，后面会展开。

---

## 3. 这个函数在整个路径里的角色

`post_attn_a2a_transpose_impl` 这条路径处理的是 post-attn 之后的 all-to-all transpose。代码中的语义注释是：

```cpp
// [bs, local_nheads, seq_len, head_dim] => [bs, local_seq_len, nheads, head_dim]
```

对应实现入口在：

- `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu:422`

在 kernel 中，CTA 会枚举一个线性的 `tile_idx`，然后调用：

```cpp
auto tile_info = get_tile_info(i, params);
push_tile_to_dst<Element, ElementVec>(bid, block_per_tile, tile_info, params);
```

可见：

- `get_tile_info` 负责把工作编号解释成一个逻辑 tile
- `push_tile_to_dst` 才真正根据这个 tile 去读 input、写 remote output、更新 barrier

所以从职责划分上说：

- `get_tile_info` 是“**tile 描述生成**”
- `push_tile_to_dst` 是“**tile 执行**”

---

## 4. 它实际上在反解怎样的线性编号

这个函数之所以看起来只有几行整数运算，却很关键，是因为它实际上对应了一个隐藏的三重逻辑循环：

```cpp
for (bs_idx = 0; bs_idx < bs; ++bs_idx) {
  for (local_tile_idx = 0; local_tile_idx < num_tiles_per_local_seq; ++local_tile_idx) {
    for (dst_rank = 0; dst_rank < world_size; ++dst_rank) {
      tile_idx =
          bs_idx * (num_tiles_per_local_seq * world_size) +
          local_tile_idx * world_size +
          dst_rank;
    }
  }
}
```

所以 `tile_idx` 不是随便编号的，它的展开顺序是：

1. 先按 `bs`
2. 再按某个目标 rank 内部的 `seq tile` 编号
3. 最内层按 `dst_rank`

`get_tile_info` 做的正是把这个线性编号反过来拆开。

---

## 5. 逐行拆解这个函数

### 5.1 `local_seq_len`

```cpp
int32_t local_seq_len = params.seq_len / params.world_size;
```

这里假设 sequence 在 Ulysses SP 维度上是**均匀切分**的。

含义是：

- 全局长度是 `seq_len`
- `world_size` 个 rank 均分
- 每个目标 rank 负责 `local_seq_len` 长度的一段 sequence

例如：

- `seq_len = 4096`
- `world_size = 8`

则：

- `local_seq_len = 512`

那么：

- rank 0 负责 `[0, 512)`
- rank 1 负责 `[512, 1024)`
- rank 2 负责 `[1024, 1536)`
- ...

---

### 5.2 `num_tiles_per_local_seq`

```cpp
int32_t num_tiles_per_local_seq = (local_seq_len + params.TILE_M - 1) / params.TILE_M;
```

这是一个标准的 `ceil_div(local_seq_len, TILE_M)`。

表示：

- 每个目标 rank 自己那一段 local sequence
- 在 `M` 方向上要被切成多少个 tile

也就是说，这个路径只沿着 sequence 维切 tile。

如果：

- `local_seq_len = 512`
- `TILE_M = 128`

则：

- `num_tiles_per_local_seq = 4`

即每个 rank 的 sequence 段会被切成 4 块。

---

### 5.3 `num_tiles_per_seq`

```cpp
int32_t num_tiles_per_seq = num_tiles_per_local_seq * params.world_size;
```

这表示：

- 对于一个 batch 样本
- 全部 `world_size` 个目标 rank 的 sequence tile 加起来
- 一共有多少个 tile

继续上面的例子：

- 每个 rank 4 个 tile
- 共 8 个 rank

则：

- `num_tiles_per_seq = 32`

这意味着一个 batch 的全局 sequence 被编码成 32 个逻辑 tile。

---

### 5.4 `bs_idx`

```cpp
int32_t bs_idx = tile_idx / num_tiles_per_seq;
```

因为一个 batch 样本占据 `num_tiles_per_seq` 个 tile，所以整除就能得到：

- 当前 tile 属于第几个 batch

这是最外层维度的反解。

---

### 5.5 `tile_idx_seq`

```cpp
int32_t tile_idx_seq = tile_idx % num_tiles_per_seq;
```

这是取出：

- 当前 batch 内部的 tile 编号

也就是去掉 batch 偏移之后，剩下的局部索引。

---

### 5.6 `dst_rank`

```cpp
int32_t dst_rank = tile_idx_seq % params.world_size;
```

这一步非常关键。

因为线性化顺序里最内层就是 `dst_rank`，所以：

- 对 `world_size` 取模
- 就能直接恢复这个 tile 的目标 rank

也就是说，相邻的 tile 编号会轮流对应不同的目标 rank。

如果 `world_size = 4`，则 batch 内的 tile 顺序是：

- `0 -> rank 0`
- `1 -> rank 1`
- `2 -> rank 2`
- `3 -> rank 3`
- `4 -> rank 0`
- `5 -> rank 1`
- ...

这不是简单的“先做完一个 rank 再做另一个 rank”，而是**按相同的 local tile offset 在 rank 间轮转**。

---

### 5.7 `seq_begin`

```cpp
int32_t seq_begin = tile_idx_seq / params.world_size * params.TILE_M + dst_rank * local_seq_len;
```

可以拆成两部分理解：

```cpp
(tile_idx_seq / world_size) * TILE_M
```

表示：

- 当前是这个目标 rank 的第几个 local sequence tile
- 即在这个 rank 的 local sequence 内部，tile 的起点偏移

而：

```cpp
dst_rank * local_seq_len
```

表示：

- 这个目标 rank 在全局 sequence 上的起始偏移

两者相加就得到：

- 当前 tile 在**全局 sequence 坐标系**里的起始位置

所以 `seq_begin` 始终是全局序列坐标，而不是 rank 内局部坐标。

---

### 5.8 `seq_end`

```cpp
int32_t seq_end =
    seq_begin + params.TILE_M >= params.seq_len ? params.seq_len : seq_begin + params.TILE_M;
```

这一步是尾块裁剪：

- 正常情况：`seq_end = seq_begin + TILE_M`
- 最后一个 tile 若越过全局 `seq_len`，则截到 `seq_len`

虽然这个路径后面有更强约束保证不会跨越 rank 边界，但这里仍然保留了一个通用的边界保护。

---

## 6. 为什么这个路径只需要 `{bs_idx, seq_begin, seq_end}`

这是理解这个函数设计最核心的一点。

在这个 post-attn transpose 路径里，tile 只在 sequence 方向切，不在 head 方向切。因此：

- tile 信息里不需要 `nh_begin / nh_end`
- 一个 tile 覆盖的是某个 batch 中、一段 sequence 上的**全部本地 heads**

这一点可以从 `push_tile_to_dst` 看出来：

```cpp
const int32_t local_nheads = nheads / world_size;
const int32_t dst_rank = tile_info.seq_begin / local_seq_len;
...
vec_output_ptr[(params.rank * local_nheads + src_nh_idx) * vec_head_dim + src_hd_idx] =
    vec_input_ptr[src_nh_idx * seq_len * vec_head_dim + src_hd_idx];
```

关键含义是：

- 每个发送 rank 持有自己的 `local_nheads`
- 这些 head 不再被切分成多个 tile
- 发送到目标 rank 后，直接写入输出中的
  `params.rank * local_nheads + src_nh_idx`
- 即把“来源 rank”映射到输出 hidden 维中的一段连续 head 区间

换句话说：

- **sequence 决定发给谁**
- **source rank 决定写到输出 hidden 维的哪一段**

因此这个 tile 描述只需要序列范围，不需要 head 范围。

这也解释了为什么它和 pre-attn 的 `get_tile_info` 明显不同。

在 pre-attn 路径中，tile 同时切 `seq` 和 `n/head`，所以 `tile_info` 里必须包含：

- `seq_begin / seq_end`
- `nh_begin / nh_end`

对应代码见：

- `src/gemm_a2a_transpose/pre_attn_a2a_transpose_impls.cu:157`

---

## 7. 这个线性化顺序为什么重要

这不是一个随意的编号方式，它和 CTA 调度策略是配套的。

在 `post_attn_all2all_transpose_kernel` 中：

```cpp
if (params.num_comm_sm > params.world_size) {
  const int32_t block_per_tile = params.num_comm_sm / params.world_size;
  for (int32_t i = bid / block_per_tile; i < total_tiles; i += params.world_size) {
    auto tile_info = get_tile_info(i, params);
    push_tile_to_dst<Element, ElementVec>(bid, block_per_tile, tile_info, params);
  }
}
```

这里 `i += params.world_size` 的效果非常关键。

因为 `tile_idx` 的展开规则是：

```cpp
tile_idx = bs_idx * (...) + local_tile_idx * world_size + dst_rank;
```

所以每次加 `world_size`：

- `dst_rank` 不变
- `local_tile_idx` 增加 1

也就是说，同一组 CTA 会连续处理：

- 同一个目标 rank
- 不同 sequence tile

这会带来两个直接好处。

### 7.1 远端写入更局部

同一 CTA 组持续写向同一个 `dst_rank`，而不是在多个目标 rank 间跳来跳去，这样：

- 远端地址局部性更好
- barrier 更新目标也更稳定

### 7.2 barrier 编号天然对齐

`push_tile_to_dst` 中 barrier 的 tile 编号是这么算的：

```cpp
int32_t dst_tile_idx =
    bs_idx * num_tiles_per_local_seq + (tile_info.seq_begin % local_seq_len) / params.TILE_M;
```

这里：

- `tile_info.seq_begin / local_seq_len` 可以重新得到 `dst_rank`
- `(tile_info.seq_begin % local_seq_len) / TILE_M` 就是目标 rank 本地 sequence 内的 tile 编号

也就是说，`get_tile_info` 的编码方式和 barrier 的索引方式是完全一一对应的。

---

## 8. 一个具体例子

假设：

- `world_size = 4`
- `bs = 2`
- `seq_len = 512`
- `TILE_M = 32`

则：

- `local_seq_len = 512 / 4 = 128`
- `num_tiles_per_local_seq = 128 / 32 = 4`
- `num_tiles_per_seq = 4 * 4 = 16`

对于一个 batch 内的 tile，顺序如下：

| `tile_idx_seq` | `dst_rank` | `local_tile_idx` | `seq_begin` | `seq_end` |
| --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | 32 |
| 1 | 1 | 0 | 128 | 160 |
| 2 | 2 | 0 | 256 | 288 |
| 3 | 3 | 0 | 384 | 416 |
| 4 | 0 | 1 | 32 | 64 |
| 5 | 1 | 1 | 160 | 192 |
| 6 | 2 | 1 | 288 | 320 |
| 7 | 3 | 1 | 416 | 448 |
| 8 | 0 | 2 | 64 | 96 |
| 9 | 1 | 2 | 192 | 224 |
| 10 | 2 | 2 | 320 | 352 |
| 11 | 3 | 2 | 448 | 480 |
| 12 | 0 | 3 | 96 | 128 |
| 13 | 1 | 3 | 224 | 256 |
| 14 | 2 | 3 | 352 | 384 |
| 15 | 3 | 3 | 480 | 512 |

这个表能说明两个事情：

### 8.1 tile 顺序不是全局 sequence 单调递增

它不是：

- 先处理 `[0, 32)`
- 再处理 `[32, 64)`
- 再处理 `[64, 96)`

而是：

- 先处理每个 rank 的第 0 块
- 再处理每个 rank 的第 1 块
- 再处理每个 rank 的第 2 块

### 8.2 `dst_rank` 是由全局 sequence 区间隐式决定的

例如：

- `[128, 160)` 一定属于 rank 1
- `[352, 384)` 一定属于 rank 2

所以后续代码直接用：

```cpp
dst_rank = tile_info.seq_begin / local_seq_len;
```

就能重新推出目标 rank。

---

## 9. 它和真实数据搬运的关系

`get_tile_info` 不负责地址计算，但它提供的 `seq_begin/seq_end` 会直接驱动 `push_tile_to_dst` 内部的数据映射。

在 `push_tile_to_dst` 中：

```cpp
int32_t src_seq_idx = (i / vec_head_dim) % tile_seq_len + tile_info.seq_begin;
int32_t dst_seq_idx = src_seq_idx % local_seq_len;
```

这里的含义是：

- `src_seq_idx` 是全局 sequence 坐标
- `dst_seq_idx` 是目标 rank 本地 sequence 坐标

例如某个 tile 的 `seq_begin = 256`，而 `local_seq_len = 128`：

- 它实际上属于 `dst_rank = 256 / 128 = 2`
- 对目标 rank 2 来说，本地 sequence 起点应当是 0
- 因此 `dst_seq_idx = 256 % 128 = 0`

所以：

- `get_tile_info` 给出的是**全局序列区间**
- `push_tile_to_dst` 再把它转换成远端 rank 的本地序列坐标

这两步配合起来，刚好完成：

- “决定发给哪个 rank”
- “决定写到目标 rank 的哪个 local seq offset”

---

## 10. 这个实现依赖的约束

这个函数虽然形式上写得比较通用，但在这个固定长度路径下，它实际上依赖一个非常重要的前提：

```cpp
FLUX_CHECK(local_seq_len % params.TILE_M == 0);
```

见：

- `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu:432`

这个约束的意义是：

- 每个 rank 的 local sequence 边界一定落在 tile 边界上
- 所以一个 tile 不会跨越两个目标 rank 的 sequence 范围

如果没有这个约束，就会出现问题：

- `seq_begin` 可能属于 rank `r`
- 但 `seq_end` 已经跨进 rank `r + 1`

这时：

- `dst_rank = seq_begin / local_seq_len` 只对 tile 前半段成立
- barrier 编号也会跟着失真
- `push_tile_to_dst` 中“一个 tile 对应一个目标 rank”的假设会被破坏

所以这条固定长度路径要求：

- `local_seq_len` 必须能被 `TILE_M` 整除

而变长 sequence 不走这个 `get_tile_info` 路径，而是走动态序列的专门实现：

- `post_attn_a2a_dyn_impl`

---

## 11. 它和 pre-attn `get_tile_info` 的差异

对比：

- `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu:153`
- `src/gemm_a2a_transpose/pre_attn_a2a_transpose_impls.cu:157`

可以看到两者风格相似，但 tile 描述粒度不同。

### post-attn 版本

只返回：

- `bs_idx`
- `seq_begin`
- `seq_end`

说明：

- tile 只按 sequence 切
- head 维全部打包发送

### pre-attn 版本

还返回：

- `nh_begin`
- `nh_end`

说明：

- tile 同时覆盖 sequence 和 head 维
- 因为 pre-attn transpose 的读写布局更复杂，需要显式管理 head 范围

所以 post-attn 这个 `get_tile_info` 的“简洁”，不是偷懒，而是由该路径的数据组织方式决定的。

---

## 12. 一句话总结它的设计思想

可以把这个函数概括成下面一句话：

> 它把 Ulysses post-attn all-to-all 的通信工作单元定义为“某个 batch、某个目标 rank、该 rank 本地 sequence 上的一段 `TILE_M` tile”，然后通过几步非常便宜的整数运算，从线性 `tile_idx` 反解出这个逻辑工作单元。

再进一步压缩成更工程化的话就是：

- 它负责**tile 调度语义的解码**
- 它不负责**tile 执行**
- 它的编号方式专门服务于**按目标 rank 聚集的 CTA 调度**
- 它的输出结果会被 `push_tile_to_dst` 用来完成：
  - 数据源坐标定位
  - 目标 rank 选择
  - 目标本地 seq 偏移计算
  - barrier tile 编号计算

---

## 13. 最终结论

`get_tile_info` 在这条路径中不是一个普通的小辅助函数，而是整个 post-attn all-to-all transpose kernel 的**tile 编码规则核心**。

它决定了：

- 一个线性 `tile_idx` 如何映射到 batch 维
- 如何映射到目标 rank
- 如何映射到该目标 rank 的 local sequence tile

之所以写成现在这个形式，是因为它恰好匹配了这条路径的三个核心事实：

1. sequence 在 `world_size` 个 rank 上均匀切分
2. tile 只沿 `M/seq` 维切分，不沿 head 维切分
3. CTA 调度希望连续处理同一目标 rank 的多个 sequence tile

因此，这段实现虽然短，但其实非常“贴布局”和“贴调度”，不是通用索引公式，而是为 Ulysses post-attn all-to-all transpose 这条具体数据通路量身定制的。
