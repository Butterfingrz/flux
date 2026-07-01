  这个类 gemm_v3_pre_attn_a2a_transpose_kernel.hpp:159 本质上不是“算法决策器”，而是一个已经被编译期参数完全定型的 device wrapper。它的职责是把运行时
  GemmAllToAllTransposeArguments 转成 CUTLASS Gemm::Arguments，并把 barrier 指针灌进 epilogue，用于发布 tile-ready 信号 gemm_v3_pre_attn_a2a_transpose_kernel.hpp:179。

  一句话概括这 3 个模板参数：
  GemmMetaT 决定“这是什么算子”，GemmHParamsT 决定“这个算子怎么切 tile、怎么调度、怎么同步”，GemmKernelT 则是前两者实例化后得到的“最终 CUTLASS kernel 类型”。

  三个模板参数

  1. GemmMetaT
     它是静态 GemmMeta 类型，不是运行时对象；GemmMeta 包含 dtype / arch / sm_core / comm_op / gemm_layout / impl / impl_spec / comm_spec 这些“算子语义级”字段
     gemm_meta.h:303。在这个类里它首先被转成 meta，然后直接约束本 kernel 只能是 Sm90，且 comm_op 只能是 _PreAttnAllToAllTranspose 或 _PreAttnQKVPackAllToAll
     gemm_v3_pre_attn_a2a_transpose_kernel.hpp:41。它还决定 dt_conf，进一步决定 ElementA/B/C/D 和是否有 bias gemm_v3_pre_attn_a2a_transpose_kernel.hpp:175。结合
     advantage_of_qkv_pack.md:1，这里最关键的是 comm_op 不是“小优化开关”，而是消费者语义选择器：A2ATranspose 对应单输出 tensor 和线性 head 映射；QKVPackA2A 对应 Q/K/V 三路拆
     包、GQA head 映射、动态 seq 支持。这就是为什么它必须进入 meta，并成为 OpRegistry 的 key 一部分 op_registry.h:143。
  2. GemmHParamsT
     它是静态 GemmHParams 类型，表示 tunable hparams，不改变“算子语义”，但会改变 kernel 形状、调度和同步粒度。GemmHParams 的字段是 impl_spec / comm_spec / tile_shape /
     gemm_kind / mainloop_stage / raster_order gemm_hparams.h:169。对这个类最重要的有三层作用。第一，gemm_kind 决定 scheduler 是 Persistent 还是 StreamK
     gemm_v3_pre_attn_a2a_transpose_kernel.hpp:49。第二，raster_order 决定 tile 的遍历方向 gemm_v3_pre_attn_a2a_transpose_kernel.hpp:242。第三，也是这里最关键的一点，
     tile_shape 不只是性能参数，它还是 barrier 协议参数：barrier 数量按 ceil_div(m, tile_m) * ceil_div(n, tile_n) 分配 gemm_v3_pre_attn_a2a_transpose_kernel.hpp:269，host 再
     把同一个 tile_m/tile_n 传给通信 kernel 作为 m_per_barrier/n_per_barrier gemm_all2all_transpose.cc:541。结合 Sm90AuxSetReady.md:147，这意味着 GemmHParamsT::tile_shape 实
     际上定义了“生产者 GEMM tile 网格”和“消费者 wait_ready barrier 网格”的共同 ABI。
  3. GemmKernelT
     它不是新的策略输入，而是由前两个参数推导出来的最终具体 kernel 类型。生成器明确就是这么做的：先 using KernelBuilder = ..._Kernel<GemmMetaT, GemmHParamsT>，再 using
     GemmKernel = decltype(KernelBuilder().gemm_kernel())，最后把这个类型作为第三个模板参数传进 device wrapper generator_utils.h:162。GemmV3BaseDevice 再把它包成
     cutlass::gemm::device::GemmUniversalAdapter<GemmKernelT> gemm_v3_impl.hpp:148。因此 GemmKernelT 的作用是“承载最终已经定型的 CUTLASS 类型信息”，比如 StrideA/B/C/D、
     EpilogueArguments、TileScheduler 等，供 to_gemm_args_impl() 拼装 arguments 时使用 gemm_v3_pre_attn_a2a_transpose_kernel.hpp:181。它本身不再决定高层语义；它是 meta +
     hparams 的编译期产物。

  和两份文档的对应关系
  Sm90AuxSetReady.md:11 说明了为什么这里的模板拆分是必要的。GemmMetaT 保证这是 pre-attn a2a/qkv-pack 这类 producer；GemmHParamsT::tile_shape 定义 ready flag 的 tile 粒度；
  GemmKernelT 则提供 epilogue 的具体类型，让 ptr_barriers[args.rank] 能被注入 Sm90AuxSetReady 的 thread args gemm_v3_pre_attn_a2a_transpose_kernel.hpp:206。随后
  Sm90AuxSetReady::end() 在 TMA store 真正完成后才 arrive_inc 发布 ready sm90_evt.hpp:230。通信侧再按同一个 m_per_barrier/n_per_barrier 把自己的 tile 映射回 producer 的
  barrier 矩形去等待 pre_attn_a2a_transpose_impls.cu:63、pre_attn_qkv_pack_a2a_impls.cu:90。

  advantage_of_qkv_pack.md:1 则解释了为什么 GemmMetaT.comm_op 必须区分两类模式。虽然 GEMM producer 侧都走这个 wrapper，但 A2ATranspose 的消费者是线性 head transpose
  pre_attn_a2a_transpose_impls.cu:145，而 QKVPackA2A 的消费者需要 Q/K/V-aware 的 head 反算和动态 seq 的 barrier 映射 pre_attn_qkv_pack_a2a_impls.cu:71。所以 GemmMetaT 里的
  comm_op 是“消费者协议”的 compile-time 选择；GemmHParamsT 里的 tile_shape 是“同步粒度”的 compile-time 选择；GemmKernelT 是把这两者落实成 CUTLASS kernel 类型的最终容器。