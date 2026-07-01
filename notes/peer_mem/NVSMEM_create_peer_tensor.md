• 核心点先说清：pre_attn_qkv_pack_a2a_impls.cu:90 本身并没有直接调用 nvshmem_put* 去“把数据推到别的 GPU”。它是一个消费侧 pull kernel。NVSHMEM 在这条链路里的作用，是先把
  GEMM 输出缓冲区和 barrier 缓冲区做成“对称显存”，再给每个 rank 准备好指向 peer 显存的可直接访问地址；随后 producer rank 把数据写进自己的对称缓冲区，consumer rank 再通过这
  些 peer 指针直接读远端数据，并在本地直接写成最终 Q/K/V layout。这就是 Ulysses 里 gemm + all2all + qkv pack 的融合方式。

  rank r: GEMM -> 写本地 symmetric comm buffer -> 发布 tile ready flag
  rank p: wait_ready(r, tile) -> 读 peer buffer[r] -> 本地写 Q/K/V

  代码链路

  1. 对称显存是用 NVSHMEM 建的，不是在通信 kernel 里临时做的。flux_create_tensor_list:435 默认会走 nvshmem_create_tensor_list:95，里面先 nvshmem_malloc/calloc，再对每个
     peer 调 nvshmem_ptr(ptr, rank_global) 取远端别名地址。也就是说，后面 kernel 里看到的 input_ptrs[remote_rank]，本质上已经是“指向 peer GPU 对称缓冲区”的设备指针了。
  2. 这些 peer 指针会在 host 侧整理后拷到 device。gemm_all2all_transpose.cc:145 里 gemm_output_buffers_ 是对称通信缓冲区，barrier_buffers_ 是对称 flag 缓冲区；随后把
     gemm_output_ptrs_ 拷进 gemm_output_ptrs_buffer_，通信 kernel 直接拿这个 device 侧指针表用。这里没有显式的 nvshmem_get/put，而是把 NVSHMEM 当成“跨 GPU 可直接寻址的共享
     内存层”。
  3. producer 侧 GEMM 并不写 peer 的最终 Q/K/V 输出，而是写“本 rank 的 symmetric GEMM 输出缓冲区”。forward_impl:548 把 gemm_output_buffer_.data_ptr() 作为 gemm_output 传给
     CUTLASS GEMM，同时把 barrier_ptrs 传进去。
  4. GEMM tile 写完以后，custom epilogue 会立刻发布 ready flag。gemm_v3_pre_attn_a2a_transpose_kernel.hpp:206 把 barrier_ptr_aux = ptr_barriers[args.rank] 传给 epilogue；
     sm90_evt.hpp:230 在 tma_store_wait<0>() 后调用 Barrier::arrive_inc(...)。system_barrier.hpp:45 里的 arrive_inc 带 fence.acq_rel.sys 的 release 语义，而 consumer 侧
     pre_attn_qkv_pack_a2a_impls.cu:63 用 ld.global.acquire.sys 轮询，所以 flag=1 代表这个 tile 的全局写回已经对其他 GPU 可见。
  5. wait_ready 做的不是“等一个 flag”，而是把当前输出 tile 反解成 producer GEMM 平面上的一个矩形依赖区间。pre_attn_qkv_pack_a2a_impls.cu:90 里先用 cusum_seq_lens 处理不等长
     seq，再用 linear_out_nh_idx_to_input_nh_idx() 把逻辑输出 head 映射回 producer 侧扁平 N 维。这正对应 wait_ready_and_pull_tile_to_local.md:325 说的“先把消费 tile 翻译成
     producer barrier 矩形，再等待所有相关 flag”。
  6. 这里最关键的 QKV 差异，是 head 映射不再线性。advantage_of_qkv_pack.md:5 说得很准：QKVPackA2A 不是单一 transpose，而是边拉边拆成 Q/K/V 三路。代码上，
     linear_out_nh_idx_to_input_nh_idx() 和 pull_tile_to_local:150 里的 is_q_head/is_k_head 正是在做这件事。rank 决定“我要哪一组 heads”，remote_rank 决定“这些 seq token 来
     自哪个 peer”。
  7. 真正的数据搬运发生在 pull_tile_to_local。它先等 wait_ready，然后直接把 params.input_ptrs[remote_rank] 当作输入基址读取远端 GEMM 输出，再按 head 类型写到本地 q_ptr/
     k_ptr/v_ptr。pre_attn_qkv_pack_a2a_impls.cu:190 到 pre_attn_qkv_pack_a2a_impls.cu:229 是核心。上面那个 //! write peer buf 注释其实有点误导，这个函数实际上是“读 peer
     buf，写本地 Q/K/V”。
  8. 融合发生在时间和布局两层。时间上，通信 kernel 在独立 comm_stream_ 上启动，gemm_all2all_transpose.cc:609 到 gemm_all2all_transpose.cc:649 让 GEMM 和通信重叠；布局上，通
     信时直接写最终 Q/K/V 张量，而不是先 all2all 成一个大 tensor 再切片/repack。这正是 advantage_of_qkv_pack.md:1 强调的收益。