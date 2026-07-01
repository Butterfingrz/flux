先把三种“显存”分开看：

1. 物理 GPU HBM 占用
2. PyTorch caching allocator 统计到的显存
3. `autograd` 图里为了 `backward` 必须保留的 `activation`

这套 NVSHMEM 设计，主要优化的是第 2 和第 3 类，不是把第 1 类凭空消掉。

## 为什么 forward 阶段通常会更省“多余显存”

当前实现里，`comm_output_buffers_` / `barrier_buffers_` / `sync_buffers_` 都是在构造 `PostAttnAllToAllTransposeOp` 时一次性创建的，见 `src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.cc:167`。之后每次 `forward` 只是重复使用这块 buffer，并把 `local_comm_output_buffer()` 直接 reshape 成 GEMM 的 `[M, K]` 输入，见 `src/a2a_transpose_gemm/ths_op/all_to_all_transpose_gemm_kernel.cc:547`。

这意味着，相比“普通 PyTorch 路径”：

* `all_to_all` 先生成一个输出 tensor
* 再 transpose/reshape/contiguous 成 GEMM 输入
* 再喂给 `matmul`

这条 fused 路径确实可以少掉一份图上可见的中间 tensor，至少少掉一次“额外 materialize + allocator 分配”的过程。
从这个意义上说，它可以避免多余的 forward 临时显存。

## 但它并不是“零额外 HBM”

因为那块 `comm_output_buffer` 不是不要内存了，而是变成了常驻 scratch buffer。
它的主成本大致就是：

```text
max_num_comm_buf * bs * local_seq * hidden_dim * dtype_size
```

其中 `local_seq = seq / sp_size`，`hidden_dim = num_heads * head_dim`。

再加上：

* **barrier_buffer**：`bs * ceil(local_seq / 256) + 1` 个 int32
* **sync_buffer**：`sp_size * sm_count` 个 int32
* **gemm_buffer**：CUTLASS workspace，也是在 `GemmWithBarirer` 里懒分配并常驻复用

所以从真实 HBM 角度，这些显存一样被占着，只是：

* 不是每次 `forward` 现申请
* 不是以 PyTorch graph intermediate 的形式存在
* 很可能也不计入 `torch.cuda.memory_allocated()` 那种纯 PyTorch allocator 统计

尤其 NVSHMEM 这部分，本质上来自 symmetric heap；`flux_shm.cc` 里分配失败时还明确提示要增大 `NVSHMEM_SYMMETRIC_SIZE`，见 `src/ths_op/flux_shm.cc:80`。这说明它占用的还是 GPU 内存，只是来源不再是 PyTorch caching allocator。

所以如果你拿 `torch.cuda.max_memory_allocated()` 去比，NVSHMEM 路径看起来可能“显存更低”；但那不等于真实 HBM 没被占。

## 真正决定训练时是否还要“额外占用显存”的，是 autograd

这里有一个关键点：当前这条 `AllToAllTransposeGemm` 路径在 repo 里只有 forward 风格接口，没有现成的 `autograd` `backward` 集成；测试也基本是 forward/perf 路径。
所以一旦你自己把它包进 `torch.autograd.Function`，核心问题就变成：

**backward 需不需要 forward 时那份 A2A 后的 GEMM 输入？**

对这个算子，答案通常是：大概率需要，至少 dW 常常需要 forward 的输入激活。

这时有三种设计：

1. 把 `forward` 的 comm buffer 直接存在 `ctx` 里，给 `backward` 用
2. 把它 `clone` 出来，单独保存
3. `backward` 里重算这份 A2A 结果

这三种里：

* **第 1 种通常不安全**。因为 `comm_output_buffer_` 是可复用 scratch，会被后续 `forward` 覆写。`autograd` 需要的是“值稳定”的 saved tensor，不是“下一次调用会被改写的共享工作区”。
* **第 2 种是最直接的**，但这就又回到了额外 activation 显存。
* **第 3 种可以不额外保存这份中间结果**，但你付出的代价是重算通信和/或重算 GEMM 输入变换，本质上类似 checkpointing 的 tradeoff。

所以，NVSHMEM + persistent scratch 并不能绕过训练里的信息守恒：
如果 `backward` 需要那份值，你不是存下来，就是重算，二者总得选一个。

### 因此，接进 autograd.Function 后，最合理的判断是分场景的

* **如果你对比的是“普通 PyTorch/NCCL 图”**（也就是会把 `all_to_all` 输出作为显式 tensor 放进图里，再接 GEMM）：
    * 这套设计有机会少掉一份图中间 activation
    * 也能避免每次 `forward` 的动态申请/释放
    * 这是实打实的内存收益
* **如果你对比的是“另一套同样做了 fuse + persistent scratch，只是底层不用 NVSHMEM，而是 CUDA IPC / 预分配用户 buffer”**：
    * 内存故事未必有本质区别
    * 真正省内存的关键是“隐藏中间 tensor + 一次性预分配 + 零拷贝复用”
    * 不在于 NVSHMEM 这三个字本身
* **如果你的 `autograd.Function.backward` 需要保留 forward 的 comm 结果**：
    * 不能直接复用这块全局 scratch 当 saved activation
    * 要么 clone/save，要么重算
    * 这时就不能说“完全不产生多余显存”

## max_num_comm_buf 其实已经暴露了这个问题

`comm_output_buffers_` 的第一维就是 `max_num_comm_buf`，说明设计者本来就知道：
如果同一个 op 实例需要容纳多份“尚未安全回收的通信结果”，就得开多槽位。

这在训练里尤其敏感：

* 如果同一层在 `backward` 之前只会有一个 `forward` in-flight，`max_num_comm_buf=1` 可能够用
* 如果有 pipeline / microbatch / 重入 / 延迟 backward，同一个模块实例可能需要多份稳定的中间状态
* 那你就得把 `max_num_comm_buf` 变大，显存线性增加

所以它不是“自动没有额外显存”，而是把问题明确变成了：

> 我要用“多少常驻 buffer 槽位”换掉“多少动态图临时 tensor/保存 tensor”。

## 最终结论

最准确的一句话是：

这套设计能避免“每次 `forward` 动态产生的一份额外中间显存”，也能把 A2A 输出从 `autograd` 图里隐藏成模块内部 scratch；但它不能消除真实 HBM 占用，而且在训练里 `backward` 如果需要这份中间值，仍然必须在“额外保存”与“重算”之间做选择。

再压缩一点：

* **对 forward/inference 内存峰值**：通常有明显优势
* **对 PyTorch 统计显存**：看起来可能更低
* **对 真实 HBM**：不是 0，只是从“临时 tensor”变成“常驻 scratch”
* **对 training/autograd**：是否真正“不多占显存”，取决于 `backward` 是保存还是重算