# Ulysses Fused 中通信逻辑算子的使用分析

## 核心结论

结合 `dev_md/ulysses_fused/all_to_all_transpose_gemm_kernel.md` 的分析，结论是对的：

- `src/a2a_transpose_gemm/ths_op/all_to_all_transpose_gemm_kernel.cc` 主要是编排器
- 真正的通信原语都落在 `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu` 里
- GEMM 侧只消费它们暴露出来的 `barrier_buffer` 和 `a2a_signal`

这条融合链路本质上是：

1. host 侧准备对称通信 buffer、tile barrier 和 block-sync buffer
2. A2A kernel 直接把数据 `store` 到目标 GPU 的 comm buffer
3. A2A kernel 用 barrier 把每个 tile 发布为 ready
4. GEMM stream 先等 `a2a_signal`，再在 kernel 内按 tile 等 `barrier == 1` 后消费

这里没有在 device 侧调用 NCCL all2all。它是“对称显存 + peer store + system-scope barrier 发布”的通信方案。

## 这些通信逻辑算子是怎么用的

先看 host 侧怎么把通信对象接起来。

`PostAttnAllToAllTransposeOp` 在 `post_attn_all_to_all_transpose_op.cc` 中：

- 分配对称 `comm_output_buffers_`
- 分配对称 `barrier_buffers_`
- 分配 `sync_buffers_`

随后它把这些远端地址列表拷到 device tensor 中，供 kernel 直接索引。

`init_all2all_copy_param()` 把这些地址灌进 `PostAttnAll2AllParams`，特别是：

- `output_ptrs`
- `barrier_ptrs`
- `sync_barriers`
- `a2a_signal`
- `num_comm_sm`

然后真正的“通信逻辑算子”主要有这几类。

## 1. `flux_barrier_all_on_stream` 和 `sync_peers_atomic`

如果 `opt.fuse_sync == false`，host 先做一次 `sp_group_barrier_async()`，也就是 stream 级的组内 barrier，再启动 copy kernel。

如果 `opt.fuse_sync == true`，kernel 内用 `sync_peers_atomic()` 做 block 级跨 GPU 对齐：

- 先对每个 peer 的 `remote_ptr` 做 `atomicCAS_system(..., 0, 1)`，表示“我的 bid 已到达”
- 再在本地 `local_ptr` 上轮询 `atomicCAS_system(..., 1, 0)`，直到所有 peer 都到达并顺手清回 0

这个原语的作用不是搬数据，而是让“对应 bid 的 CTA 在所有 GPU 上起跑一致”。

## 2. 远端写入算子

在 transpose 路径，核心写入就是 `push_tile_to_dst()` 里的：

```cpp
vec_output_ptr[...] = vec_input_ptr[...];
```

这里通过：

- `dst_rank = seq_begin / local_seq_len` 选目标 GPU
- `(rank * local_nheads + src_nh_idx)` 把本 rank 的 head 分片写入目标 buffer 的全局 head 槽位

也就是说，这个 store 同时完成了“all2all”和“transpose”。

在 a2a-only 路径，逻辑相同，但索引由 Cute layout 承担：

```cpp
gOutput_vec(bs_idx, seq_idx, hidden_idx) = gInput_vec(bs_idx, seq_idx, hidden_idx);
```

动态 seq 版本只是把输入/输出 stride 改成 `cusum_seq_lens` 驱动的变长布局，通信原语本身没变。

## 3. `__syncthreads` + `fence.acq_rel.sys` + `atomicAdd_system` + `st.global.release.sys`

这是 tile ready 发布协议的核心。

先：

```cpp
__syncthreads();
```

保证本 CTA 内所有线程都已经完成该 tile 的数据 store。

再由线程 0 对 `dst_barrier[tile_id]` 做：

```cpp
atomicAdd_system(dst_barrier, -1);
```

参与完成计数。

最后一个完成者在发现新值等于：

```cpp
-world_size * block_per_tile
```

时，执行：

```cpp
st.global.release.sys.b32 = 1
```

把该 tile 正式发布为 ready。

这组原语的语义是：

> 所有 rank/CTA 对这个 tile 的远端写都完成并且 system-scope 可见了，现在消费者可以读。

## 4. `st.relaxed... a2a_signal` 和 `CUStreamWaitValue`

`a2a_signal` 是粗粒度信号，不表示某个 tile ready，只表示：

> A2A kernel 已经启动

copy kernel 开头只有 `bid == 0 && threadIdx.x == 0` 的线程把它写成 1。

GEMM 侧在真正 launch CUTLASS kernel 之前用：

```cpp
CUStreamWaitValue(stream, a2a_signal, 1, CU_STREAM_WAIT_VALUE_EQ);
```

做等待。

所以：

- `a2a_signal` 是 kernel 级“发车信号”
- 不是 tile 级 ready 标志

## 5. `SystemBarrier::wait_eq` / `WarpBarrier::wait_eq`

这才是 GEMM 侧真正消费通信结果的逻辑算子。

`barrier_buffer` 和 `m_per_barrier` 被封进 `A2ATransposeGemmKernelArguments`，再传给 CUTLASS GEMM device args。

在 SM90 consumer GEMM kernel 里，producer warp 在装载 A 矩阵对应的数据块之前，先执行：

```cpp
SystemBarrier::wait_eq(params.ptr_barrier, thread_idx, data_chunk_id_end, 1);
```

当工作块切换到新的 data chunk 范围时，再执行：

```cpp
WarpBarrier::wait_eq(params.ptr_barrier, thread_idx, id, 1);
```

这说明 GEMM 不是等“整个 all2all 完成”再算，而是按 tile/chunk 粒度边等边算，这是融合 overlap 的关键。

## 把这些算子串起来看

`dev_md/ulysses_fused/all_to_all_transpose_gemm_kernel.md` 里说 `all_to_all_transpose_gemm_kernel.cc` 是 orchestrator，这一点非常关键。真正的通信逻辑是：

- host 侧构造对称 `output_ptrs / barrier_ptrs / sync_ptrs`
- copy kernel 用 `sync_peers_atomic` 做 CTA 对齐
- 用 peer store 把数据直接写到目标 GPU 的 comm buffer
- 用 `atomicAdd_system + release store` 把 tile 发布为 ready
- GEMM stream 先用 `a2a_signal` 等 copy kernel 起跑
- GEMM kernel 再用 `SystemBarrier::wait_eq / WarpBarrier::wait_eq` 按 tile 消费

另外，fused 主路径显式禁止 `skip_barrier`，说明 tile barrier 不是附属品，而是通信和 GEMM 能安全重叠的前提。

## 更完整地看这条链路

### 1. 编排层只负责把通信和计算接起来

`all_to_all_transpose_gemm_kernel.cc` 不是底层通信 kernel，而是组合算子编排器。

它在 `forward_impl()` 里的核心动作是：

1. 从 `a2a_op.local_comm_output_buffer()` 取出本 rank 的通信结果，并 reshape 成 GEMM 输入视图 `[M, K]`
2. 在当前 stream 上启动 `a2a_op.run(...)`
3. 在 `compute_stream` 上调用 `gemm_op.forward(...)`
4. GEMM 通过 `barrier` 和 `a2a_signal` 与通信侧衔接

也就是说，主路径是：

```text
post_attn_input
  -> all2all / transpose
  -> local comm buffer [bs, local_seq, hidden]
  -> reshape to [M, K]
  -> GEMM
```

不是 `GEMM -> all2all`。

### 2. 通信侧真正提供给 GEMM 的只有两类同步对象

从 GEMM 的视角，通信侧最终只暴露两样东西：

- `a2a_signal`
- `barrier_buffer`

其中：

- `a2a_signal` 负责告诉 GEMM “copy kernel 已经开始工作，可以进入等待态”
- `barrier_buffer` 负责告诉 GEMM “具体哪些 tile 已经 ready，可以实际读取”

这两个信号的粒度不同：

- `a2a_signal` 是 kernel 级
- `barrier_buffer[tile_id]` 是 tile 级

### 3. 为什么必须用 tile barrier

融合路径里 `skip_barrier` 被禁止，这不是偶然设计。

原因是：

- 如果没有 tile barrier，GEMM 只能在全量通信完成后统一启动
- 那样通信和计算就无法真正 overlap
- 当前实现的价值正是在于：通信一边 push tile，GEMM 一边消费已经 ready 的 tile

所以这里的 barrier 不只是正确性同步，也是性能机制。

### 4. transpose 路径和 a2a_only 路径的区别

`post_attn_a2a_transpose_impls.cu` 里其实有三条通信实现：

- `post_attn_all2all_transpose_kernel`
- `post_attn_all2all_kernel`
- `post_attn_all2all_dyn_seq_kernel`

区别在于：

#### transpose 路径

输入是：

```text
[bs, local_nheads, seq_len, head_dim]
```

输出要变成：

```text
[bs, local_seq_len, nheads, head_dim]
```

这里 `push_tile_to_dst()` 既做跨 rank 发送，也做 head / seq 维重排。

#### a2a_only 路径

输入本来已经更接近通信后布局：

```text
[bs, seq_len, local_nheads, head_dim]
```

所以通信逻辑可以写成 Cute tensor 的 group copy，代码更规则。

#### dyn_seq 路径

只是把 seq 的切分从固定 `local_seq_len` 改成 `cusum_seq_lens` 描述的变长分段。

但无论哪条路径，通信同步协议都是同一套：

- peer write
- CTA 内同步
- 计数 barrier
- release publish
- GEMM wait

## 一句话总结

这个融合通信部分的“逻辑算子”本质上不是一个单独的 collective API，而是一套分层协议：

```text
组内起跑同步
-> 远端直接写
-> tile 完成计数并发布
-> GEMM 按 tile 等待并消费
```

因此，`src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu` 中的通信部分，不是一个普通的 all2all 封装，而是为 `ulysses fused gemm + all2all transpose` 专门设计的、能支持 tile 级 overlap 的细粒度通信执行层。
