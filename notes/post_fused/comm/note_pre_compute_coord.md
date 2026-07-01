# 关于 fused all2all + gemm 中“预先得到 tile 全局信息”的深入分析

## 1. 核心判断

这套方案能成立，关键并不是“persistent GEMM scheduler 直接告诉通信 kernel 去写哪块 peer memory”，而是通信侧和计算侧预先共享了同一套全局坐标系与内存布局。

通信侧先把每张 GPU 的对称通信 buffer 和 barrier buffer 预分配出来，且所有 rank 都拿到了彼此的基址指针，见：

- `src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.cc:167`
- `src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.cc:203`

因此发送端并不需要问 GEMM “目标地址是什么”，它只需要根据自己手上的 tile 逻辑信息，把元素映射到一个预先约定好的全局输出布局里。

`get_tile_info()` 给出 `{bs_idx, seq_begin, seq_end}`，`push_tile_to_dst()` 再把它转成：

- `dst_rank = src_seq / local_seq_len`
- `dst_seq = src_seq % local_seq_len`
- `global_nh = rank * local_nheads + src_nh`

并直接写入：

```cpp
output_ptrs[dst_rank][bs, dst_seq, global_nh, hd]
```

对应实现见：

- `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu:93`

这一步完全是“生产者视角”的地址计算，依赖的是固定布局协议，不依赖 GEMM scheduler。

---

## 2. 为什么 A2A 能直接写到 GEMM 最终要读的地址

更重要的是，这个通信 buffer 的物理布局就是后续 GEMM 的 A 矩阵布局。

通信结果在本地被视为：

```cpp
[bs, local_seq, nheads, head_dim]
```

可见：

- `src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.cc:275`

随后它被直接 reshape 成：

```cpp
[M, K]
```

交给 GEMM：

- `src/a2a_transpose_gemm/ths_op/all_to_all_transpose_gemm_kernel.cc:547`

所以这里的“融合”本质上不是通信结束后再做一次中间重排，而是 A2A 直接写到 GEMM 最终要读的那块矩阵里。

换句话说，通信侧知道 peer memory 中该写哪，是因为：

1. 远端 buffer 的基址是预先知道的
2. 输出 tensor 的逻辑布局是预先约定好的
3. 当前 tile 的全局坐标信息足够把元素落到这个布局中的唯一位置

这里不需要 GEMM scheduler 参与“地址决定”。

---

## 3. scheduler 真正起作用的地方

persistent / stream-k scheduler 的关键作用在消费侧，不在生产侧。

GEMM kernel 一启动，就通过 scheduler 拿到当前 work tile 的全局信息：

- `work_tile_info.M_idx`
- `work_tile_info.N_idx`
- `work_tile_info.L_idx`

见：

- `src/a2a_transpose_gemm/sm90_consumer_gemm_tma_warpspecialized_cooperative.hpp:498`

然后它在真正发起 TMA/load 之前，用 `M_idx` 计算自己当前需要的输入 A 的 `M` 范围，再把这个 `M` 范围映射成 barrier chunk id：

```cpp
data_chunk_id_start = M_idx * TILE_SIZE_M / m_per_data_chunk
data_chunk_id_end   = ...
```

见：

- `src/a2a_transpose_gemm/sm90_consumer_gemm_tma_warpspecialized_cooperative.hpp:503`
- `src/a2a_transpose_gemm/sm90_consumer_gemm_tma_warpspecialized_cooperative.hpp:568`

只有等这些 barrier 变成 `1` 之后，它才去读那块 A 数据：

- `src/a2a_transpose_gemm/sm90_consumer_gemm_tma_warpspecialized_cooperative.hpp:535`

所以准确地说：

- 通信 kernel 负责“把全局逻辑 tile 写到预定的 peer 地址”
- GEMM scheduler 负责“在消费前知道自己当前需要哪段全局 M，并等待对应 barrier ready”

两边不是同一个索引器，但它们共享同一个全局 M 坐标协议和同一个 barrier 分块协议。

---

## 4. 为什么这和 persistent GEMM 很契合

是的，你说的“每个 SM 在计算前能得到当前 tile 的全局 info”确实是一个重要前提，但这个前提不专属于 persistent scheduler；任何能在 load 前知道当前 tile 全局 `M` 范围的调度方式都可以做。

persistent scheduler 特别合适，是因为它让常驻 CTA / warpgroup 能动态取下一个 tile，再按 tile / chunk 粒度做“等数据到了再算”，这样通信和计算可以在同一轮 kernel 生命周期里持续重叠，而不是整批通信结束后再统一启动计算。

它的优势主要是：

- CTA 常驻，不需要为每一小块数据重新 relaunch
- scheduler 能持续给出当前 tile 的全局 `M/N/L` 信息
- kernel 可以在 mainloop load 之前按需等待 barrier
- 通信到达和计算消费之间形成细粒度流水

因此 persistent scheduler 在这里不是“告诉通信侧地址”的工具，而是“让计算侧按全局 tile 坐标做 just-in-time 消费”的工具。

---

## 5. 这套 fused 方案真正依赖的契约

这套方案成立，依赖的是下面几条契约同时成立。

### 5.1 对称、peer-visible 的通信内存

每个 rank 都有对称分配的 comm buffer 和 barrier buffer，发送端能拿到 peer base pointer。

也就是说，跨 GPU store 的物理前提是：

- peer memory 可见
- 对称 buffer 已创建
- barrier 也是同样可跨 GPU 访问的地址

这对应的是“物理可达性”。

### 5.2 通信输出布局和 GEMM 输入布局完全一致

通信写完后，不需要再做一次“从通信格式转 GEMM 格式”的额外转换。

这对应的是“逻辑布局一致性”。

发送端按：

```cpp
[bs, dst_seq, global_nh, hd]
```

写入，接收端直接按：

```cpp
[M, K]
```

解释同一块内存。

这才使得 “A2A + GEMM” 可以真正重叠，而不是“通信完后再整理输入”。

### 5.3 固定长度 transpose 的 tile 不跨 shard

固定长度 transpose 路径强制：

```cpp
local_seq_len % TILE_M == 0
```

因此一个通信 tile 不会跨 seq shard，`dst_rank` 和 barrier slot 在整个 tile 内恒定。

见：

- `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu:431`

这保证了：

- `dst_rank = seq_begin / local_seq_len` 可以一次算出
- 整个 tile 都写到同一个 `output_ptrs[dst_rank]`
- 整个 tile 都对应同一个 barrier chunk

这对应的是“tile 语义稳定性”。

### 5.4 barrier chunk 规则一致

这里 `m_per_barrier()` 直接返回通信侧的 `TILE_M`：

- `src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.h:85`

然后它被传给 GEMM kernel 作为 `m_per_data_chunk`：

- `src/a2a_transpose_gemm/gemm_v3_post_attn_a2a_transpose_kernel.hpp:130`

这意味着 barrier 的编号规则，是通信侧和计算侧共享的一套 `M` 方向 chunk 规则。

注意这里不要求“通信 tile 和 GEMM tile 完全一一对应”。

真正要求的是：

- GEMM 能把自己当前 `M` tile 覆盖的行区间
- 映射成一个或多个 barrier chunk

所以两边对齐的是 chunk 粒度，不一定是同一个 tile 编号。

### 5.5 发布-订阅式同步协议

发送端不是写完数据就算结束，而是：

1. 对 peer buffer 完成 store
2. 做 system-scope fence
3. 最后一个贡献者用 release store 把 barrier 置为 `1`

消费者则在 barrier 变成 `1` 后再读。

因此 barrier 的语义不是：

- “有人开始写了”

而是：

- “这块数据已经完整并且可见地发布完毕”

这对应的是“跨 GPU 内存可见性契约”。

---

## 6. 所以到底是不是“依赖 scheduler 提前知道全局 info”

更精确的回答是：

- **通信侧写 peer 地址**：不依赖 GEMM scheduler，本质依赖的是固定输出布局和 tile 逻辑信息
- **计算侧决定何时消费**：依赖 scheduler 在 load 前提供当前 tile 的全局 `M` 坐标

因此如果你问：

> “其前提条件和底层逻辑，是不是跟 persistent-gemm kernel 中的 scheduler 调度方式，能够在每个 SM 计算前得到这一块 tile 的一些全局 info 有关？”

答案是：

> **有关系，但关系主要发生在消费侧，而不是生产侧。**

更完整一点说：

- 生产侧靠 `get_tile_info` / `push_tile_to_dst` 自己解出全局 tile 信息，决定写到哪块 peer memory
- 消费侧靠 persistent scheduler 解出当前 GEMM work tile 的全局 `M/N/L` 信息，决定应该等哪些 barrier，再去读哪块本地 A buffer
- 两边之所以能对接，是因为它们共同服从同一套 global-`M` / chunk / buffer-layout 约定

所以真正的融合基础不是“scheduler 替通信算地址”，而是：

> 通信和计算对同一块全局 A 矩阵，使用了同一套坐标语义；scheduler 负责让计算在正确时刻消费这块矩阵，而通信负责把数据按这套语义写进去。

---

## 7. 一句话总结

A2A 能直接写 peer memory，是因为目标地址由“共享的全局布局协议”决定；GEMM 能边等边算，是因为 scheduler 在消费前提供了当前 tile 的全局 `M` 信息，从而把“这块数据该不该读”映射到 barrier chunk。融合成立的根本不是 scheduler 替通信算地址，而是通信和计算对同一块全局 A 矩阵使用了同一套坐标语义。
