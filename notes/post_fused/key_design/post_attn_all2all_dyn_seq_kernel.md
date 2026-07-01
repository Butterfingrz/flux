## 核心设计思路

`post_attn_all2all_dyn_seq_kernel`是 `post_attn_all2all_kernel` 的参数化泛化。 它保持了完全相同的 kernel 骨架、block 分发、barrier 协议，仅将三处"均匀分割"硬编码替换为运行时参数：

| 泛化点 | Variant 2 (Static) | Variant 3 (Dynamic) |
| :--- | :--- | :--- |
| 每 rank 的 `seq_len` | `seq / world_size` | `cusum_seq_lens[r+1] - cusum_seq_lens[r]` |
| CUTE Layout | `LayoutRight{}` 隐式 stride | `make_stride(total_seq*hidden, hidden, 1)` 显式 |
| 输入基址 | 固定（CUTE 切片） | `input_ptr + cusum[remote_rank] * hidden` |

### 关键数据结构：cusum_seq_lens 前缀和

```text
seq_lens       = [120, 100, 140, 80]
cusum_seq_lens = [0,  120, 220, 360, 440]
```

嵌入 kernel 参数结构体中（`int32_t cusum_seq_lens[kMaxWorldSize+1]`），以 $O(1)$ 给出任意 rank 的序列起止位置。

### 为什么需要显式 stride

在动态场景下，处理 `remote_rank` 的数据是全局输入 tensor `[bs, total_seq, hidden]` 中的一个不连续子区域。shape 是 `(bs, remote_seq_len, hidden)`，但 batch 方向的物理 stride 是 `total_seq * hidden`（不是 `remote_seq_len * hidden`）。`LayoutRight{}` 会假设 shape 与 stride 一致，因此必须用 `make_stride()` 显式指定。

### 输出 stride 的交错设计

输出 buffer 逻辑布局为 `[bs, remote_seq, world_size, hidden]`，各 rank 写入自己的槽位（`offset = rank * hidden`），seq 方向 stride = `world_size * hidden`。这使得所有 rank 完成写入后，buffer 自然就是 `[bs, local_seq, nheads*hd]` = GEMM 的 `[M, K]` 输入。

### Buffer 预分配策略

构造时按 `total_seq / world_size` 的最大可能值分配对称 buffer，运行时通过 `slice(0, 0, M*K)` 只取实际需要的部分。

### 适用场景

DP + SP 混合并行 inference：不同请求的变长序列被分配到 SP 组内不同 rank，导致各 rank 持有不同长度的 seq 片段。仅支持 `a2a_only=true`（seq-major 输入），不支持 transpose 模式（因为 `push_tile_to_dst()` 的地址公式依赖均匀分割）
