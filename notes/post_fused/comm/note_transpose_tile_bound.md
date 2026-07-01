# 关于 transpose 路径中 tile 不跨 rank seq shard 边界的分析

## 1. 核心结论

这里的关键不是“`dst_rank` 恰好能从 `seq_begin` 算出来”，而是这条固定长度 transpose 路径把每个 tile 的语义定义成了：

- 某个 `bs_idx`
- 某个固定的目标 rank `dst_rank`
- 该目标 rank 的 local sequence shard 内，一段长度正好为 `TILE_M` 的连续子区间
- 当前发送 rank 的全部 `local_nheads`

只要这个语义成立，`push_tile_to_dst()` 里就可以在进入循环前只算一次

```cpp
dst_rank = tile_info.seq_begin / local_seq_len;
```

然后整个 tile 的所有元素都写到同一个 `output_ptrs[dst_rank]`，并共享同一个 barrier tile id。相关代码在：

- `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu`
- `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu:93`
- `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu:153`
- `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu:423`

---

## 2. 为什么固定长度路径一定不会跨 shard

设：

```cpp
L = local_seq_len
T = TILE_M
L % T == 0
```

`get_tile_info()` 生成的 tile 起点是：

```cpp
seq_begin = dst_rank * L + local_tile_idx * T
```

其中 `local_tile_idx` 的范围是：

```cpp
0 <= local_tile_idx < L / T
```

所以：

```cpp
seq_begin_max = dst_rank * L + (L / T - 1) * T
              = dst_rank * L + L - T
```

因此：

```cpp
seq_end = seq_begin + T <= dst_rank * L + L = (dst_rank + 1) * L
```

这就说明一个 tile 的整个区间始终满足：

```cpp
[seq_begin, seq_end) ⊆ [dst_rank * L, (dst_rank + 1) * L)
```

也就是说，这个 tile 完整落在同一个 rank 的 seq shard 里，不会跨边界。

顺带一提，在这条固定长度路径里，`seq_end = min(seq_begin + T, seq_len)` 这个 `min` 基本是防御式写法；由于 `L % T == 0` 且 `seq_len = world_size * L`，这里实际上不会出现真正的尾块。`total_tiles` 也正好是精确值，不是“带余数的 ceil tile 数”。

---

## 3. 为什么 `push_tile_to_dst()` 能只算一次 `dst_rank`

`push_tile_to_dst()` 里先做：

```cpp
const int32_t dst_rank = tile_info.seq_begin / local_seq_len;
```

然后循环内部每个元素只变化：

```cpp
src_seq_idx = ... + tile_info.seq_begin;
dst_seq_idx = src_seq_idx % local_seq_len;
```

因为前面已经证明了对整个 tile 都有：

```cpp
floor(src_seq_idx / local_seq_len) == dst_rank
```

所以：

- `output_ptrs[dst_rank]` 对整个 tile 恒定成立
- `dst_seq_idx = src_seq_idx % local_seq_len` 只是把全局 seq 坐标转成目标 rank 的 local seq 坐标
- barrier 也可以只按这一个 `dst_rank` 的 tile 去更新

也就是这几行为什么是合法的：

```cpp
ElementVec *vec_output_ptr = reinterpret_cast<ElementVec *>(params.output_ptrs[dst_rank]) + ...
int32_t *dst_barrier = static_cast<int32_t *>(params.barrier_ptrs[dst_rank]) + dst_tile_idx;
```

对应代码在：

- `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu:107`
- `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu:137`

---

## 4. “全 tile 的含义”到底是什么

在这条路径里，一个 tile 的完整语义可以精确表述为：

> 当前 rank 把自己持有的 `local_nheads`，在 `bs_idx` 这个 batch 上、针对目标 rank `dst_rank` 的 local sequence shard 中第 `local_tile_idx` 段 `TILE_M` token，整体搬运到远端 rank 的通信缓冲区中，并写入输出 hidden 维里属于“当前 source rank”的那一段 head 区间。

也就是说，一个 tile 内部：

- `bs_idx` 固定
- `dst_rank` 固定
- `seq` 只在目标 rank 的本地 shard 内滑动
- `src_nh_idx` 在当前 rank 的 `local_nheads` 内滑动
- 写入输出时 head 维偏移固定是 `params.rank * local_nheads`

所以这个 tile 是一个“单目标 rank、单 seq-shard 子块、全本地 heads”的通信原子单元。

---

## 5. 如果没有这个约束，会具体错在哪里

举个反例：

```cpp
world_size = 2
local_seq_len = 10
TILE_M = 6
```

这时 `10 % 6 != 0`。rank 0 的第二个 tile 会变成：

```cpp
[6, 12)
```

它已经跨过了 rank 0 shard `[0, 10)`，后两项 `10, 11` 实际属于 rank 1。

但当前代码仍会先算出：

```cpp
dst_rank = seq_begin / local_seq_len = 6 / 10 = 0
```

于是整个 tile 都会被写进 `output_ptrs[0]`。这样：

- `src_seq_idx = 10, 11` 本该去 rank 1
- 却会被错写到 rank 0 buffer
- `dst_seq_idx = src_seq_idx % 10` 还会回绕成 `0, 1`
- barrier 也只会更新 rank 0 的对应 tile

所以这个 `FLUX_CHECK(local_seq_len % TILE_M == 0)` 不是性能优化，而是这套索引与同步模型成立的必要条件。

---

## 6. 为什么动态序列路径完全换了写法

动态路径 `post_attn_all2all_dyn_tile_comm()` 不再依赖

```cpp
dst_rank = seq_begin / local_seq_len
```

而是直接显式传入 `remote_rank`，再用：

```cpp
remote_rank_local_seq_start = cusum_seq_lens[remote_rank];
remote_rank_local_seq_len = cusum_seq_lens[remote_rank + 1] - ...
```

来构造该 rank 自己的局部视图。原因很直接：

- 变长场景下没有统一的 `local_seq_len`
- shard 边界不再等距
- 不能再靠一次整数除法从 `seq_begin` 反推出 rank

对应代码在：

- `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu:304`
- `src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.cc:145`

---

## 7. 一句话总结

固定长度 transpose 路径里，`local_seq_len % TILE_M == 0` 保证了“一个 tile = 一个目标 rank 的一个完整 local seq 子块”这个语义恒成立，因此 `dst_rank`、输出缓冲区和 barrier 都能按 tile 级别一次确定，而不需要在 tile 内逐元素分流。
