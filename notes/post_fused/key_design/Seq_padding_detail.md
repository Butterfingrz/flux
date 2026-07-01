我已经确认一个关键事实：在这两个核心文件里根本没有 `seq_padding` 这个显式字段。真实语义要拆成三层来看：`TILE_M` 尾块截断、对称 buffer 的 max capacity 预留、以及动态 `seq_lens_cpu` 下只消费有效 prefix。下面我把这三层分别对应到代码路径。

以实际代码为准，`seq_padding` 在这条链路里不是一个独立字段，而是被拆成了两类完全不同的语义：

* **capacity padding**：为了复用对称通信 buffer，host 在构造算子时按一个更大的 `max_seq_len` 预分配容量。
* **runtime valid seq**：每次真正通信和 GEMM 只处理当前输入里的有效 seq，或由 `seq_lens_cpu` 指定的有效前缀。

这两类语义在 transpose 融合路径和 a2a_only + dyn_seq 路径里的处理方式完全不同。

### 1. 在 `post_attn_a2a_transpose_impls.cu` 里，transpose 路径本身不“处理 `seq_padding`”

* `post_attn_all2all_transpose_kernel` 把 `params.seq_len` 当成真实全局 seq 长度来切 tile、选 dst_rank、算 barrier slot。(`src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu:153`)
* 它的核心假设是固定均匀分片：`local_seq_len = params.seq_len / params.world_size`，并且强制 `local_seq_len % TILE_M == 0`。(`src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu:108`, `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu:432`)
* `get_tile_info()` 和 `push_tile_to_dst()` 都建立在“一个 tile 完全属于一个目标 rank”这个前提上；`dst_rank = tile_info.seq_begin / local_seq_len` 只算一次，全 tile 复用。(`src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu:111`)
* 所以如果你把输入 seq pad 到更长，然后把这个更长的长度作为 `params.seq_len` 传进来，这些 padded 位置会被当成真实 token 正常通信、正常发布 barrier、也会被下游 GEMM 当成真实 M 行消费。这个 kernel 没有任何“跳过 padding token”的逻辑。
* `seq_end = min(seq_begin + TILE_M, params.seq_len)` 只是普通尾块截断保护。(`src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu:163`) 在支持的 transpose 场景里，由于 `local_seq_len % TILE_M == 0`，这通常不是“padding-aware 的尾块处理”，而只是边界安全写法。

这和 `deep_analysis_coord_orchestration.md` 里的总结一致：transpose 路径依赖固定 `local_seq_len` 和 `TILE_M` 对齐，靠闭式公式做 coord 编排，而不是靠 mask/长度表跳过 padding。(`dev_md/ulysses_post_fused/key_design/deep_analysis_coord_orchestration.md`)

### 2. 真正的“`seq_padding` 处理”发生在 host 的容量预留和前缀裁切，不在 transpose device kernel 里

* 构造 `AllToAllTransposeGemm` 时传入的 seq 先被保存到 `PostAttnAllToAllTransposeOp::seq_`，它主要用于分配对称缓冲区容量。(`src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.cc:43`)
* `create_symetric_buffers()` 按这个容量分配 `comm_output_buffers_` 和 `barrier_buffers_`，形状是基于 `seq_ / sp_size_` 的，而不是某次运行的真实 seq。(`src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.cc:167`)
* 但每次真正运行时，`init_all2all_copy_param()` 又会把本次输入的真实 `seq_len` 写进 `copy_param_.seq_len = input.size(...)`。(`src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.cc:107`)
* 也就是说：`seq_` 是 capacity，`copy_param_.seq_len` 是本次 run 的 real seq。前者负责“预留多大 buffer”，后者负责“本次实际搬多少数据”。

### 3. 在 host `all_to_all_transpose_gemm_kernel.cc` 里，`seq_padding` 的核心手法是“只消费有效前缀”

* `forward_impl()` 如果拿到了 `seq_lens_cpu`，不会把整个预分配 comm buffer 都喂给 GEMM，而是先算本 rank 的真实 `M = bs * cur_local_seq_len`。(`src/a2a_transpose_gemm/ths_op/all_to_all_transpose_gemm_kernel.cc:529`)
* 然后它从 `local_comm_output_buffer()` 里只截前 `M * K` 个元素，reshape 成 GEMM 输入 `[M, K]`。(`src/a2a_transpose_gemm/ths_op/all_to_all_transpose_gemm_kernel.cc:547`)
* 这一步非常关键：它说明 host 对 seq padding 的处理不是“把 padded 区域清零再算”，而是“只把有效 prefix 暴露给 GEMM，尾部 capacity 根本不读”。

同样的思路也出现在纯 A2A 返回路径里：`get_comm_result()` 也是只切前 `nelems = bs * local_seq_len * nheads * head_dim`，返回一个按真实 local seq 长度裁切过的 view/copy。(`src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.cc:277`)

### 4. 动态 seq 路径为什么能工作：因为它把有效数据密集打包到 comm buffer 前缀

* 动态路径不是 transpose kernel，而是 `post_attn_all2all_dyn_seq_kernel`。(`src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu:387`)
* host 会先把 `seq_lens_cpu` 变成 `cusum_seq_lens`。(`src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.cc:145`)
* kernel 侧再用 `remote_rank_local_seq_start` 和 `remote_rank_local_seq_len` 只处理每个 rank 的真实有效段。(`src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu:313`)
* 更重要的是，它的 `outputPerGroupGmemLayout` 用的是“真实 local seq 长度”做 stride，而不是预分配 capacity 的 stride。(`src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu:325`)
* 这等价于把有效输出密集写到 comm buffer 最前面的连续区域里；host 再用前面说的 `slice(0, 0, M*K)` 只取这段有效前缀给 GEMM。(`src/a2a_transpose_gemm/ths_op/all_to_all_transpose_gemm_kernel.cc:548`)

这其实就是这个目录里真正的 seq padding 处理模型：
* buffer 按 `max_seq_len` 预分配
* 动态 A2A 只写真实长度
* GEMM/返回值只读真实长度
* 尾部 padding capacity 不参与语义

### 5. 一个很关键但不明显的细节：尾部 padded capacity 不是每轮都清零

* `comm_output_buffers_` 只在创建时 `init_zero=true`。(`src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.cc:171`)
* 每轮结束 `reset_signals()` 只清 barrier，不清 comm buffer。(`src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.cc:415`)
* 这进一步说明“padding 区域”的正确性不是靠每轮写零维持的，而是靠 host 永远不去读那部分无效尾部。

### 6. 结合测试代码，`max_seq_len` 的 padding 只是 host 侧容量 padding

* 测试里动态场景会把构造时的 `max_seq_len` 设成 `ceil(max(seq_lens_cpu), 128) * world_size`。(`test/python/a2a_transpose_gemm/test_a2a_transpose_gemm.py:420`, `test/python/a2a_transpose_gemm/test_post_attn_a2a.py:274`)
* 但真正输入 tensor 的长度是 `total_seq_len = sum(seq_lens_list)`，不是这个 padded `max_seq_len`。(`test/python/a2a_transpose_gemm/test_a2a_transpose_gemm.py:134`, `test/python/a2a_transpose_gemm/test_post_attn_a2a.py:110`)
* 参考实现 `torch_post_attn_all_to_all_transpose()` 也只是按真实 `seq_lens_cpu` 做 `all_to_all_single` 的 split，不做额外 padding token 语义处理。(`python/flux/testing/ulysses_sp_utils.py:119`)

### 7. 最终结论

* 对你关心的 post-attn transpose 融合路径来说，`seq_padding` 不是 device kernel 内部支持的 feature。真实实现是：要么满足固定 `local_seq_len` 和 `TILE_M` 对齐约束，按真实 `seq_len` 全量处理；要么直接不支持。
* 真正的“padding-aware”机制在这个目录里是 host 主导的：预分配大 buffer，动态 kernel 只把有效 seq 密集写入前缀，host/GEMM 再只消费前缀。
* 所以如果严格限定到 `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu` 的 transpose 路径，答案其实是：它不处理 seq padding，它要求调用方避免把 padding 当成需要被剥离的无效 token。
* 如果扩展到整个 `src/a2a_transpose_gemm/ths_op/all_to_all_transpose_gemm_kernel.cc` 主编排，答案是：它通过“capacity padding + valid-prefix slicing”处理 padded capacity，但这只在动态 a2a_only 路径上真正成立。

如果你愿意，我下一轮可以把这个问题再进一步收束成一张“capacity seq / runtime seq / effective GEMM M / barrier slots”四者关系图，专门解释为什么动态路径必须把数据 dense-pack 到 comm buffer 前缀。