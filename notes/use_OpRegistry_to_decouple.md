## 一、连接纽带：OpRegistry 分发链

### 1.1、gemm_all2all_transpose.cc 与 gemm_v3_pre_attn_a2a_transpose_kernel.hpp 的关系

  关键发现：二者从未直接 #include，通过 OpRegistry 解耦

  `.cc 是 Host 端编排者`
  `.hpp 是 Device 端 GEMM kernel 定义者`。
  `连接它们的是构建期代码生成器产出的注册文件`：

  构建期：gen_gemm_a2a_transpose → 生成 .cu → #include .hpp → 实例化模板 → 注册到 OpRegistry
  运行时：.cc → OpRegistry::get_op(meta, hparams) → 取出 .hpp 定义的 Device 实例 → 调用 run()



### 1.2、参数转换层

  .hpp 的 to_gemm_args_impl() 是核心翻译层——把 .cc 组装的业务语义 GemmAllToAllTransposeArguments（input/weight/barrier_ptrs/sm_margin）转换为 CUTLASS 底层
  GemmArguments（ptr_A/stride_A/epilogue.thread.barrier_ptr_aux/hw_info.sm_count）。



## 二、OpRegistry 分发链

### 2.1 .hpp 如何被编译和注册

 .hpp 文件定义的是模板类，本身不产生任何可执行代码。真正的实例化发生在构建时代码生成器生成的 .cu 文件中：

 构建流程：
 CMakeLists.txt (src/gemm_a2a_transpose/CMakeLists.txt)
     ↓ 调用
 gen_gemm_a2a_transpose (src/generator/gen_gemm_a2a_transpose.cc)
     ↓ 遍历 GemmMeta × GemmHParams 搜索空间，生成
 src/gemm_a2a_transpose/registers/flux_gemm_meta_xxx.cu
     ↓ 每个 .cu 文件中包含
 #include "gemm_a2a_transpose/gemm_v3_pre_attn_a2a_transpose_kernel.hpp"
     ↓ 并用具体的 <GemmMetaT, GemmHParamsT> 实例化模板，注册到 OpRegistry：

 static bool _dummy_reg = (
     OpRegistry::instance().register_creator(
         []() { return std::make_unique<
             GemmV3PreAttnAllToAllTranspose_Device<MetaT, HParamsT_0, Kernel_0>
         >(); },
         MetaT{}, HParamsT_0{}, 0),
     true);

 也就是说：
 - 编译期：代码生成器枚举所有 (meta, hparams) 组合，实例化模板并注册到 OpRegistry
 - 运行时：.cc 中通过 OpRegistry::instance().get_op(meta, hparams) 按 key 查表取出对应的 GemmOperatorBase 实例


### 2.2、.cc 如何获取和调用 kerne

// gemm_all2all_transpose.cc:541-544
 UnifiedGemmHParams hparams = OpRegistry::instance().get_hparams(meta, rt_config);
 std::unique_ptr<GemmOperatorBase> cutlass_op = OpRegistry::instance().get_op(meta, hparams);

 返回的 cutlass_op 实际类型就是 GemmV3PreAttnAllToAllTranspose_Device<...>，但 .cc 只通过 GemmOperatorBase 接口与之交互：

 cutlass_op->get_barrier_workspace_size(gemm_args)   // 查 barrier buffer 大小
 cutlass_op->get_workspace_size(gemm_args)            // 查 workspace 大小
 cutlass_op->run(gemm_args, workspace, stream)        // 启动 GEMM kernel


### 2.3 完整分发链路

 gemm_all2all_transpose.cc                    gemm_v3_pre_attn_a2a_transpose_kernel.hpp
 ━━━━━━━━━━━━━━━━━━━━━━━━━━                   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 forward_impl() {
   meta = get_gemm_meta(...)
   hparams = OpRegistry.get_hparams(meta, rt)
   cutlass_op = OpRegistry.get_op(meta, hparams) ──→ GemmV3PreAttnAllToAllTranspose_Device
   tile_m, tile_n = hparams.tile_shape()

   gemm_args = GemmAllToAllTransposeArguments{
       .m, .n, .k,
       .barrier_ptrs = barrier_ptrs_.data(),   ──→ to_gemm_args_impl() 中被转成
       .sm_margin = sm_margin + num_comm_sm     │   epilogue.thread.barrier_ptr_aux
   }                                            │       = ptr_barriers[args.rank]
                                                │
   cutlass_op->run(gemm_args, ws, stream) ──────→ run() → to_gemm_args() → to_gemm_args_impl()
                                                │   → 转成 CUTLASS GemmArguments
                                                │   → hw_info.sm_count = total - sm_margin
                                                │   → GemmUniversalAdapter::run()
                                                │       → GEMM kernel 在 GPU 执行
                                                │       → epilogue 中 Sm90AuxSetReady::end()
                                                │           → tma_store_wait<0>()
                                                │           → Barrier::arrive_inc(flag)
 }



## 三、三条关键数据通道

两个文件之间有三条核心数据通道，每条都承载着不同的语义：

### 通道 1：barrier_ptrs —— 连接 GEMM producer 与 comm consumer 的信号线

 写入端 (.cc L562-565)：
 gemm_args = GemmAllToAllTransposeArguments{
     .barrier_ptrs = this->barrier_ptrs_.data(),  // void** ，指向各 rank 的 barrier buffer
 };

 转换端 (.hpp L195, L225-226)：
 auto ptr_barriers = reinterpret_cast<int **>(args.barrier_ptrs);
 epilogue.thread = {
     ...,
     {.barrier_ptr_aux = ptr_barriers[args.rank]}  // 只取本 rank 的 barrier 指针
 };

 使用端 (sm90_evt.hpp:240)：
 Barrier::arrive_inc(params_ptr->barrier_ptr, thread_idx, tile_idx);

 语义：.cc 持有所有 rank 的 barrier 指针（通过 NVSHMEM/IPC 分配），将整个指针数组传入。.hpp 中的 to_gemm_args_impl() 只取 ptr_barriers[args.rank]（本 rank 的），因为 GEMM
 kernel 只需要往自己的 barrier buffer 写 ready flag。远端 rank 的 barrier buffer 由通信 kernel 去读。


### 通道 2：sm_margin —— SM 资源分区的协商

 写入端 (.cc L563)：
 .sm_margin = sm_margin + num_comm_sm   // 用户指定的 margin + 通信 SM 数

 消费端 (.hpp L253-254)：
 hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0)
                    - args.sm_margin;

 语义：.cc 把 num_comm_sm（分配给通信 kernel 的 SM 数量）加到 sm_margin 里传给 GEMM kernel。.hpp 用它来限制 GEMM 可用的 SM 数量。这确保 GEMM 和 comm kernel 各自拥有独立的
 SM 子集，防止死锁。


### 通道 3：tile_shape —— Producer-Consumer 间的唯一契约

 定义端 (.hpp L42, L274-276)：
 static constexpr auto hparams = to_gemm_hparams(GemmHParamsT{});
 auto [tile_m, tile_n, tile_k] = hparams.tile_shape();
 std::size_t nflags = ceil_div(args.m, tile_m) * ceil_div(args.n, tile_n);

 传递端 (.cc L542, L632-634)：
 auto [tile_m, tile_n, _] = hparams.tile_shape();   // 从同一个 hparams 取出 tile shape
 // ...然后传给通信 kernel：
 a2a_transpose_impl(..., tile_m, tile_n, ...);

 语义：tile_m 和 tile_n 是连接 producer 和 consumer 的唯一约定。
 - .hpp 中的 Sm90AuxSetReady::end() 按 tile_layout(m, n) 写 flag（sm90_evt.hpp:237）
 - .cc 把同一个 tile_m/tile_n 作为 m_per_barrier/n_per_barrier 传给通信 kernel
 - 通信 kernel 的 wait_ready() 用 m_per_barrier/n_per_barrier 反算 barrier 索引

 如果两侧对 tile shape 理解不一致，consumer 读到的 barrier 索引就会错位——要么提前读（数据未就绪，读到脏数据），要么永远等不到（死锁）。



## 四、get_barrier_workspace_size() 的桥接作用

 .hpp 中 override 了基类的 get_barrier_workspace_size() (L270-278)：

 std::size_t get_barrier_workspace_size(std::any const &var_args) const override {
     const auto &args = std::any_cast<GemmAllToAllTransposeArguments>(var_args);
     auto [tile_m, tile_n, tile_k] = hparams.tile_shape();
     std::size_t nflags = ceil_div(args.m, tile_m) * ceil_div(args.n, tile_n);
     return align_buffer(nflags * sizeof(int));
 }

 .cc 中调用它来验证 barrier buffer 是否足够大 (L567-568, L601)：

 int64_t barrier_workspace_size = cutlass_op->get_barrier_workspace_size(gemm_args);
 FLUX_CHECK(this->barrier_buffer_.nbytes() >= barrier_workspace_size);

 注意 .cc 的构造函数中分配 barrier buffer 时用的是保守上界（最小 tile 32×32）(L305-310)，而运行时通过这个方法获取实际需要的精确大小来校验。这体现了 .cc（资源分配者）和
 .hpp（粒度定义者）之间的协作。


## 五、参数转换的详细映射

 .hpp 的 to_gemm_args_impl() (L181-262) 是两个文件之间最核心的翻译层，将 .cc 组装的业务语义参数转换为 CUTLASS 可理解的底层参数：

 GemmAllToAllTransposeArguments          CUTLASS GemmArguments
 (.cc 组装)                               (.hpp 转换)
 ━━━━━━━━━━━━━━━━━━━━━━━━━               ━━━━━━━━━━━━━━━━━━━━━

 .input  ──────────────────→  mainloop.ptr_A + stride_A
 .weight ──────────────────→  mainloop.ptr_B + stride_B
 .bias   ──────────────────→  epilogue.ptr_C + stride_C  (可选)
 .gemm_output ─────────────→  epilogue.ptr_D + stride_D
 .alpha / .beta ───────────→  epilogue.thread.alpha / beta
 .barrier_ptrs[rank] ──────→  epilogue.thread.barrier_ptr_aux   ← Sm90AuxSetReady 使用
 .m / .n / .k ─────────────→  problem_shape = {m, n, k}
 .sm_margin ───────────────→  hw_info.sm_count = total_SM - sm_margin

 未映射但隐含在 hparams 中：
   tile_shape ─────────────→  CollectiveEpilogue / CollectiveMma 的 tile 配置
   raster_order ───────────→  scheduler.raster_order
   gemm_kind ──────────────→  TileScheduler (Persistent / StreamK)

注意：.cc 传入的 barrier_ptrs 是 void**（所有 rank 的指针数组），而 .hpp 只取 ptr_barriers[args.rank] 一个 int* 传入 epilogue。这是因为`GEMM kernel 只需要写本 rank 的 barrier`，`而通信 kernel 需要读所有 rank 的 barrier（通信 kernel 直接从 .cc 拿到完整指针数组`。


## 六、Epilogue 融合链的构建（.hpp 独有的职责）

 .hpp 中 sm90_collective_epilogue() (L58-135) 构建的 EVT 融合链是整个融合算子的核心创新点，.cc 对此完全不感知：

 CUTLASS 标准 epilogue:    EVT_D = alpha * acc  (或 beta * C + alpha * acc)
                              ↓ 写 D 到 global memory

 本 kernel 的 epilogue:    CustomEVT = Sm90EVT<Sm90AuxSetReady, EVT_D>
                              ↓ (1) EVT_D 正常计算 + TMA store D
                              ↓ (2) Sm90AuxSetReady::visit() 透传（不修改数值）
                              ↓ (3) Sm90AuxSetReady::end():
                              ↓      tma_store_wait<0>()           // 确保 D 落入 gmem
                              ↓      Barrier::arrive_inc(flag)     // 发布 ready flag

 .cc 对此的唯一感知是：它知道 GEMM epilogue 会写 barrier flag，所以需要在启动前 reset_barrier() 清零，并在启动后让 comm kernel 去读这些
 flag。具体怎么写的、什么时候写的、用什么内存序写的——这些全部封装在 .hpp + sm90_evt.hpp 内部。



## 七、不同步调的 DispatchPolicy 调整

.hpp 对 CUTLASS 标准 epilogue 的 DispatchPolicy 做了一处重要修改 (L64-69)：

 using DispatchPolicy = cutlass::epilogue::Sm90TmaWarpSpecialized<
     /*StagesC=*/1,
     /*StagesD=*/1,          // ← 从默认值改为 1
     OldDispatchPolicy::FragmentSize,
     OldDispatchPolicy::ReuseSmemC,
     OldDispatchPolicy::DelayTmaStore>;

 `StagesD = 1 的含义：限制 epilogue 的 D store pipeline 深度为 1`。这意味着 `CTA 在 epilogue 中一次只处理一个 tile 的 TMA store`。
 这对 Sm90AuxSetReady::end() 至关重要——tma_store_wait<0>() 等待的是"所有 in-flight TMA store 完成"，`如果 StagesD > 1 则可能有多个 tile 的 store 在 flight`
 `tma_store_wait<0>() 就无法精确地对应到"当前 tile已写完"`

 .cc 对此无感知也无需感知


## 八、分层协作模型

 ┌──────────────────────────────────────────────────────────────┐
 │            gemm_all2all_transpose.cc  (Host 编排层)           │
 │                                                              │
 │  ┌─ 构造期 ──────────────────────────────────────────────┐   │
 │  │  分配对称 buffer (NVSHMEM/IPC)                         │   │
 │  │  分配 barrier buffer (各 rank 可互访)                   │   │
 │  │  创建 comm_stream_ (高优先级, NonBlocking)              │   │
 │  │  创建 ready_event_, comm_event_                        │   │
 │  └────────────────────────────────────────────────────────┘   │
 │                                                              │
 │  ┌─ forward_impl() ─────────────────────────────────────┐   │
 │  │  1. 组装 GemmAllToAllTransposeArguments               │   │
 │  │     ├─ .barrier_ptrs  ← 所有 rank 的 barrier 指针     │   │
 │  │     └─ .sm_margin     ← margin + num_comm_sm          │   │
 │  │                            │                           │   │
 │  │  2. OpRegistry.get_op() ───┼──→ 取出 kernel 实例       │   │
 │  │                            │                           │   │
 │  │  3. reset_barrier + sp_group_barrier_all               │   │
 │  │                            │                           │   │
 │  │  4. cutlass_op->run() ─────┼──→ 启动 GEMM kernel      │   │
 │  │     (在 gemm_stream 上)    │                           │   │
 │  │                            │                           │   │
 │  │  5. 在 comm_stream 上启动通信 kernel                   │   │
 │  │     ├─ 传入 tile_m/tile_n 作为 m_per_barrier/n_per_    │   │
 │  │     │  barrier (与 GEMM 的 tile_shape 一致)            │   │
 │  │     └─ 传入所有 rank 的 barrier_ptrs                   │   │
 │  │                                                        │   │
 │  │  6. comm_event → 主 stream 等待 → 返回                 │   │
 │  └────────────────────────────────────────────────────────┘   │
 │                            │                                  │
 │         OpRegistry         │                                  │
 │     (编译期注册, 运行时查表) │                                  │
 │                            │                                  │
 └────────────────────────────┼──────────────────────────────────┘
                              │
                  ┌───────────▼───────────────────────────────────┐
                  │  gemm_v3_pre_attn_a2a_transpose_kernel.hpp    │
                  │             (GEMM Kernel 定义层)              │
                  │                                               │
                  │  GemmV3PreAttnAllToAllTranspose_Kernel:       │
                  │    ├─ sm90_collective_epilogue()               │
                  │    │   └─ 构建 Sm90EVT<Sm90AuxSetReady, EVT_D>│
                  │    │      (在 epilogue 末尾写 barrier flag)    │
                  │    ├─ tile_scheduler() → Persistent/StreamK   │
                  │    └─ gemm_kernel() → GemmUniversal 组装      │
                  │                                               │
                  │  GemmV3PreAttnAllToAllTranspose_Device:       │
                  │    ├─ to_gemm_args_impl():                    │
                  │    │   ├─ 转换 input/weight/bias → A/B/C/D   │
                  │    │   ├─ barrier_ptrs[rank] → epilogue arg   │
                  │    │   └─ sm_count = total - sm_margin        │
                  │    └─ get_barrier_workspace_size():            │
                  │        └─ ceil_div(M,tile_m)*ceil_div(N,tile_n)│
                  └───────────────────────────────────────────────┘

 核心关系：
 - .cc 是编排者（orchestrator），负责"什么时候做什么、在哪个 stream 上做、用哪些 buffer"
 - .hpp 是执行者（executor），负责"怎么算 GEMM、算完后怎么发信号"
 - 二者通过 OpRegistry 解耦，通过 GemmAllToAllTransposeArguments 传参，通过 tile_shape 约定 barrier 粒度
 - .cc 不知道 epilogue 内部实现；.hpp 不知道 host 编排逻辑。它们各自可以独立演进，只要保持三条数据通道（barrier_ptrs、sm_margin、tile_shape）的语义一致