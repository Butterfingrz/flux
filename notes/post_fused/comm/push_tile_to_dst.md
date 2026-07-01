# `push_tile_to_dst` 深入分析

## 整体作用

`push_tile_to_dst` 是 `post_attn_all2all_transpose_kernel` 的核心搬运函数：它把当前 rank 持有的一个 seq tile，从输入布局 `[bs, local_nheads, seq_len, head_dim]` 重排后，直接写到目标 rank 的通信 buffer 中，目标端最终形成 `[bs, local_seq_len, nheads, head_dim]`。

调用点和函数体分别在：

- `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu` 中的 `post_attn_all2all_transpose_kernel`
- `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu` 中的 `push_tile_to_dst`

它的逻辑可以直接写成：

```cpp
dst_rank   = src_seq / local_seq_len;
dst_seq    = src_seq % local_seq_len;
global_nh  = rank * local_nheads + src_nh;

output_ptrs[dst_rank][bs, dst_seq, global_nh, hd_pack] =
    input[bs, src_nh, src_seq, hd_pack];
```

这里的 “push” 不是抽象概念，而是真的由发送端 GPU 对 `output_ptrs[dst_rank]` 发起 store。`output_ptrs` 和 `barrier_ptrs` 来自对称通信 buffer，底层由 `flux_create_tensor_list` 创建，走 NVSHMEM 或 CUDA IPC，所以这些指针是可跨 GPU 直接访问的。

## Tile 计算

- tile 的元信息由 `get_tile_info()` 生成，核心是把全局 `(bs, seq)` 空间按 `TILE_M` 沿 seq 维切块，并按 `dst_rank` 交错编号。
- `dst_rank = tile_idx_seq % world_size`
- `seq_begin = (tile_idx_seq / world_size) * TILE_M + dst_rank * local_seq_len`

这意味着同一批次内 tile 顺序是：

1. rank0 的第 0 块
2. rank1 的第 0 块
3. ...
4. rankN 的第 0 块
5. 然后再到 rank0 的第 1 块

因为 transpose 路径强制 `local_seq_len % TILE_M == 0`，所以一个 tile 不会跨 rank 的 seq shard 边界，`dst_rank = seq_begin / local_seq_len` 在 `push_tile_to_dst()` 里可以一次算出、全 tile 复用。

当 `num_comm_sm > world_size` 时，会有多个 CTA 协同拷同一个 tile。此时：

- `group_id = bid % block_per_tile`
- 每个 CTA 处理 tile 线性空间中的一个子序列
- 循环步长是 `block_per_tile * blockDim.x`

因此多个 CTA 会把一个 tile 的元素空间均匀拆开，不会重叠写，也不会漏写。

## Store 和地址计算

- `ElementVec` 决定一次 store 的粒度。对 BF16，若对齐成立，`ElementVec = uint4`，一次搬 16B，也就是 8 个 BF16；否则退化成标量 `Element`。
- 所以 `src_hd_idx` 不是“单个标量列”，而是“head_dim 上的 pack 下标”。

线性空间 `i` 被拆成三维：

```cpp
src_hd_idx  = i % vec_head_dim;
src_seq_idx = (i / vec_head_dim) % tile_seq_len + tile_info.seq_begin;
src_nh_idx  = i / (vec_head_dim * tile_seq_len);
```

也就是说，遍历顺序是：

1. `head_dim pack` 最快
2. `tile 内 seq` 次之
3. `local head` 最慢

这正好让相邻线程优先访问/写入相邻的 `head_dim pack`，利于合并访存。

输入地址：

```cpp
vec_input_ptr = input + bs_idx * local_seq_len * vec_hidden_dim + src_seq_idx * vec_head_dim;
```

再访问：

```cpp
vec_input_ptr[src_nh_idx * seq_len * vec_head_dim + src_hd_idx];
```

两段合起来，等价于标准线性下标：

```cpp
(((bs_idx * local_nheads + src_nh_idx) * seq_len + src_seq_idx) * vec_head_dim + src_hd_idx)
```

输出地址：

```cpp
vec_output_ptr = output_ptrs[dst_rank] + bs_idx * local_seq_len * vec_hidden_dim +
                 dst_seq_idx * vec_hidden_dim;
```

再访问：

```cpp
vec_output_ptr[(rank * local_nheads + src_nh_idx) * vec_head_dim + src_hd_idx];
```

这等价于：

```cpp
(((bs_idx * local_seq_len + dst_seq_idx) * nheads + global_nh) * vec_head_dim + src_hd_idx)
```

真正把 tile “推”到目标 GPU 的那一行，就是：

```cpp
vec_output_ptr[...] = vec_input_ptr[...];
```

如果 `dst_rank != rank`，这就是一次 peer global store；如果 `dst_rank == rank`，就是本地显存 store。

## Barrier Store 逻辑

数据写完后先执行：

```cpp
__syncthreads();
```

作用是保证当前 CTA 内所有线程都完成本 tile 的数据 store。

然后线程 0 计算这个 tile 在目标 GPU barrier buffer 里的槽位：

```cpp
int32_t num_tiles_per_local_seq = (local_seq_len + params.TILE_M - 1) / params.TILE_M;
int32_t dst_tile_idx =
    bs_idx * num_tiles_per_local_seq + (tile_info.seq_begin % local_seq_len) / params.TILE_M;
```

这个 `dst_tile_idx` 对应的正是：

- 当前 batch `bs_idx`
- 目标 rank 本地 `local_seq_len` 内的第几个 seq tile

barrier buffer 的大小也是按这个粒度分配的，外加最后一个元素作为 `a2a_signal`。

接下来执行：

```cpp
asm volatile("fence.acq_rel.sys;\n");
int32_t *dst_barrier = static_cast<int32_t *>(params.barrier_ptrs[dst_rank]) + dst_tile_idx;
int32_t rank_cnt = atomicAdd_system(dst_barrier, -1);
```

这里的关键点是：

- `dst_barrier` 初值是 0
- 每有一个发送贡献者完成该 tile 的写入，就对它做一次 `-1`
- 所以 barrier 的中间状态会变成 `-1, -2, -3, ...`

这里不是在“直接置 ready”，而是在做一个 completion counting。

为什么需要计数？

因为一个目标 tile 不是由单一发送者写完的，而是由所有 rank 一起补齐 `nheads` 维。

对目标 rank 上某个 tile 来说：

- 每个源 rank 负责写入自己那一段 `local_nheads`
- 所有 rank 都写完后，目标 tile 才算完整

如果 `num_comm_sm > world_size`，同一个 tile 还会被多个 CTA 协同完成，所以总贡献者数量不是只有 `world_size`，而是：

```cpp
world_size * block_per_tile
```

因此最后一个完成者满足：

```cpp
if (rank_cnt - 1 == -1 * world_size * block_per_tile) {
    asm volatile("st.global.release.sys.b32 [%0], 1;\n" : : "l"(dst_barrier));
}
```

这里要特别注意 `atomicAdd_system` 的返回值：

- 它返回的是“修改前”的旧值 `rank_cnt`
- 修改后的新值是 `rank_cnt - 1`

所以判断条件本质上是在检查：

```cpp
new_value == -world_size * block_per_tile
```

也就是：

- 所有应该完成该 tile 的 rank/CTA，都已经完成了数据写入
- 当前线程就是最后一个完成者

此时它再执行：

```cpp
st.global.release.sys.b32 [dst_barrier], 1
```

把这个 tile 的 barrier 从负计数状态改成 `1`，正式发布为 ready。

## 为什么不是直接把 barrier 设成 1

如果每个 rank 一写完就直接把 barrier 设成 1，会有两个问题：

1. 第一个完成的发送者就可能提前把 tile 标成 ready
2. 消费者此时读到的 tile 只包含部分 head 分片，数据不完整

所以这里必须分两步：

1. 所有贡献者先做 `atomicAdd_system(..., -1)` 参与计数
2. 只有最后一个贡献者才能 `store 1`

这就把 barrier 的语义从“有人开始写了”变成了“所有人都写完了”。

## 为什么需要 `fence.acq_rel.sys` 和 `release store`

这里真正重要的不是把某个 int 写成 1，而是要保证：

> 当消费者看到 barrier == 1 时，它之前读到的 tile 数据一定已经全部对系统范围可见。

这就是：

```cpp
asm volatile("fence.acq_rel.sys;\n");
```

和：

```cpp
asm volatile("st.global.release.sys.b32 [%0], 1;\n" : : "l"(dst_barrier));
```

组合使用的原因。

可以把它理解成下面这个顺序约束：

1. 先完成对远端 output buffer 的所有 global store
2. 做 system-scope fence，禁止这些数据写被重排到 barrier store 之后
3. 最后用一个 system-scope release store 把 barrier 置为 1

这样消费者只要以匹配的同步语义观察到这个 `1`，就能安全地认为：

- 对应 tile 的数据已经完整
- 而且数据已经对跨 GPU 的消费者可见

## 与消费者的对应关系

接收侧 GEMM 不会盲读通信 buffer，而是先按 tile barrier 等待：

```cpp
SystemBarrier::wait_eq(params.ptr_barrier, thread_idx, data_chunk_id_end, 1);
```

或对跨 chunk 的情况逐个等待：

```cpp
for (int id = data_chunk_id_start; id <= data_chunk_id_end; ++id) {
  SystemBarrier::wait_eq(params.ptr_barrier, thread_idx, id, 1);
}
```

也就是说，消费者的判定条件非常简单：

```cpp
barrier[tile_id] == 1
```

但这个 `1` 背后隐含的真实语义是：

- 所有源 rank 已经把这个 tile 对应的 head 分片都写完
- 如果该 tile 由多个 CTA 协同搬运，那么这些 CTA 也全部完成
- 数据 store 已经在 system scope 上发布完成

所以消费者一旦等到 `1`，就可以把该 tile 当作“完整可读”的输入块交给后续 GEMM。

## 与 `a2a_signal` 的区别

这里还要区分两个信号：

### `a2a_signal`

```cpp
asm volatile("st.relaxed.gpu.global.L1::no_allocate.b32 [%0], 1;" : : "l"(params.a2a_signal));
```

它只表示：

- A2A copy kernel 已经启动

用于 GEMM stream 在宏观上等待 copy kernel 发车。

### `dst_barrier`

```cpp
st.global.release.sys.b32 [dst_barrier], 1
```

它表示：

- 某个具体 tile 已经完整 ready，可被消费

所以：

- `a2a_signal` 是 kernel 级别的启动通知
- `dst_barrier[tile_id]` 是 tile 级别的数据就绪通知

二者粒度完全不同。

## 一句话总结

`push_tile_to_dst` 里 “store 把该 tile 标记为 ready” 的本质，不是普通地写一个标志位，而是一个严格的跨 GPU 发布协议：

1. 所有发送贡献者先把该 tile 的数据写入目标 GPU 的通信 buffer
2. 每个贡献者对该 tile 的 barrier 做一次 system-scope `atomicAdd(-1)` 参与完成计数
3. 最后一个完成者在确认所有 rank/CTA 都已到齐后，执行 `st.global.release.sys.b32 = 1`
4. 消费者通过等待 `barrier == 1`，安全地读取该 tile，并保证读到的是完整且已发布的数据

因此，这个 `store 1` 不是“有人写过了”的标志，而是“这个 tile 的所有跨 GPU 写入已经全部完成，并且现在可以被下游安全消费”的发布点。
