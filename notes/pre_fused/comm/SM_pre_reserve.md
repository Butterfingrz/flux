## 一、显式的 SM 预留设计 + 持久化 block 特性共同实现的 `Pre-attn` 的 `GEMM + all_to_all` 实现，通信 kernel 的每个 CTA block 会实际独占一个 SM



  一、SM 的显式分区机制

  GEMM 侧主动让出 SM

  gemm_all2all_transpose.cc:549-563：
  gemm_args = GemmAllToAllTransposeArguments{
      ...
      .sm_margin = sm_margin + num_comm_sm   // ← 关键：把 num_comm_sm 折算进 margin
  };

  gemm_v3_pre_attn_a2a_transpose_kernel.hpp:252-254（to_gemm_args_impl）：
  hw_info.sm_count =
      cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0) - args.sm_margin;
  //  GEMM 可用 SM = total_SM - user_margin - num_comm_sm

  通信 kernel 使用剩余 SM

  pre_attn_a2a_transpose_impls.cu:210：
  int32_t grid_size = param.NUM_COMM_SM;   // CTA 数量 = num_comm_sm

  pre_attn_qkv_pack_a2a_impls.cu:325：
  int32_t grid_size = params.num_comm_sm;  // 同上

  所以整体分区是：

  全 GPU SM 资源
  ├── GEMM (PersistentScheduler): total_SM - user_margin - num_comm_sm 个 SM
  └── Comm kernel:                num_comm_sm 个 CTA block（映射到剩余 SM）
      (user_margin 用于其他开销)

  ---
  二、通信 kernel 为什么会"实际占满"其 SM

  原因 1：Persistent Block 模式 —— 不退出直到所有 tile 处理完

  两个通信 kernel 都是持久化 block 设计，不是 one-shot：

  A2A Transpose kernel (pre_attn_a2a_transpose_impls.cu:185-197)：
  __global__ void pre_attn_all2all_transpose_kernel(...) {
    int32_t num_block_per_group = param.NUM_COMM_SM / param.world_size;
    int32_t group_id = blockIdx.x % num_block_per_group;
    int32_t remote_rank = blockIdx.x / num_block_per_group;

    for (int i = group_id; i < num_tiles_per_rank; i += num_block_per_group) {
      // ← 循环处理该 rank 的所有 tile，直到全部完成才退出
      pull_tile_to_local<...>(group_id, num_block_per_group, remote_rank, ...);
    }
  }

  QKV Pack A2A kernel (pre_attn_qkv_pack_a2a_impls.cu:281-311)：
  - 当 num_comm_sm >= world_size：每个 block 专属一个 remote_rank，循环处理该 rank 的所有 tile
  - 当 num_comm_sm < world_size：每个 block 轮询多个 remote_rank 的所有 tile

  原因 2：wait_ready() 自旋等待 —— 占用 warp slot，不释放

  通信 tile 的粒度（TILE_S=256, TILE_NH=4）通常覆盖多个 GEMM tile（tile_m × tile_n），因此每次 pull_tile_to_local 内部都要先等待多个 GEMM barrier flag：

  A2A kernel 的 wait_ready (pre_attn_a2a_transpose_impls.cu:63-97)：
  __device__ void wait_ready(...) {
    // 把通信 tile 坐标映射回 GEMM barrier 网格，得到要等待的矩形区域
    int32_t barrier_m_begin = producer_m_begin / param.m_per_barrier;
    int32_t barrier_m_end   = (producer_m_end - 1) / param.m_per_barrier;
    int32_t barrier_n_begin = producer_n_begin / param.n_per_barrier;
    int32_t barrier_n_end   = (producer_n_end - 1) / param.n_per_barrier;

    int32_t num_barriers = (barrier_m_end-barrier_m_begin+1) * (barrier_n_end-barrier_n_begin+1);

    for (int32_t i = threadIdx.x; i < num_barriers; i += blockDim.x) {
      int32_t *flag_ptr = barrier_ptr + ...;
  #pragma unroll 1
      while (ld_acquire(flag_ptr) != 1) {   // ← 全 1024 个线程自旋！
      }
    }
    __syncthreads();   // 等所有线程都通过屏障
  }

  ld.global.acquire.sys.b32 是一条带 acquire 语义的全局内存 load，在 flag 变为 1 之前，所有 32 个 warp 都卡在这里反复发射内存请求。

  这意味着：

  SM warp 调度器状态（通信 block 在 wait_ready 期间）：
    warp 0:  spin on ld.acquire → not ready → 重发
    warp 1:  spin on ld.acquire → not ready → 重发
    ...
    warp 31: spin on ld.acquire → not ready → 重发

    → 32 个 warp 全部 stall，SM 无有效工作可做
    → 但 warp slot 被占用，GEMM CTA 无法上 SM（CTA 不可抢占）

  ---
  三、通信 kernel 是否"必须"独占 SM？—— 并非绝对

  硬件层面无强制保证

  CUDA 不提供 SM 级别的独占分配，grid_size = num_comm_sm 只是说"我需要这么多 CTA"。理论上：
  - 若 comm block 的寄存器压力足够低，SM 可以并发调度多个 block（occupancy > 1）
  - 若 GEMM 和 comm block 的资源允许，它们可以共享同一个 SM

  但通信 kernel 没有使用 shared memory（pull_tile_to_local 全是 global memory 操作），寄存器压力也很低，occupancy 较高，每个 SM 理论上可以放 2 个 comm block（SM90 最大 64
  warps，每个 block 32 warps）。

  设计上已经通过 SM margin 避免竞争

  尽管硬件不强制，系统设计主动通过 sm_margin + num_comm_sm 让 GEMM 退出那些 SM：

  实际效果：
    [SM 0 ... SM N-num_comm_sm-1]   → GEMM PersistentScheduler 占用
    [SM N-num_comm_sm ... SM N-1]   → 留给 comm kernel CTA
    [+ sm_margin]                    → 给其他开销的缓冲

  这样做的核心原因是防止死锁：
  - GEMM 必须运行才能写 barrier flag
  - comm kernel 在等 barrier flag（自旋）
  - 如果 comm block 的自旋占满了 GEMM 需要的 SM → 死锁

  ---
  四、两种通信模式的 SM 调度差异

  ┌─────────────────────────────┬───────────────────────────────────────────────────────────────┬────────────────────────────────────────────────────────────────┐
  │            维度             │                      A2ATranspose kernel                      │                       QKVPackA2A kernel                        │
  ├─────────────────────────────┼───────────────────────────────────────────────────────────────┼────────────────────────────────────────────────────────────────┤
  │ 约束                        │ NUM_COMM_SM % world_size == 0（强制）                         │ num_comm_sm % world_size == 0 OR world_size % num_comm_sm == 0 │
  ├─────────────────────────────┼───────────────────────────────────────────────────────────────┼────────────────────────────────────────────────────────────────┤
  │ 当 num_comm_sm ≥ world_size │ 每 group num_comm_sm/world_size 个 block 负责一个 remote_rank │ 同左                                                           │
  ├─────────────────────────────┼───────────────────────────────────────────────────────────────┼────────────────────────────────────────────────────────────────┤
  │ 当 num_comm_sm < world_size │ 不支持（FLUX_CHECK 报错）                                     │ block 轮询多个 rank（round-robin），SM 数更少但要处理更多 rank │
  ├─────────────────────────────┼───────────────────────────────────────────────────────────────┼────────────────────────────────────────────────────────────────┤
  │ 自旋期间 SM 浪费            │ 相同，所有 warp stall                                         │ 相同                                                           │
  └─────────────────────────────┴───────────────────────────────────────────────────────────────┴────────────────────────────────────────────────────────────────┘

  这说明 A2ATranspose 要求 num_comm_sm 必须是 world_size 的整倍数，而 QKVPackA2A 更灵活，可以用更少的 SM 覆盖所有 rank（代价是串行化）。

  ---
  五、整体 SM 时序图（含自旋阶段）

  时间 →

  GEMM stream:
    [barrier_reset][sync][EventRecord]──[GEMM CTA0..CTA_K 并发运行, 逐 tile 写 barrier]──
                                                             ↓ 每个 tile 完成 → barrier[tile]=1
  comm stream:
    ──────────────(wait ready_event)──(CUStreamWaitValue buf[0]==1)──
                                                                      [comm block0..blockN-1]
                                                                        ↑        ↑
                                                                wait_ready()  pull_tile()
                                                                 (自旋等)     (NVLink 拉取)
                                                                 ← 持续循环直到所有 tile 完成 →

  SM 占用视图：
    SM 0~K: GEMM PersistentScheduler CTA（一直在算）
    SM K~K+C: comm CTA（持续持有，自旋等或 NVLink 拉取）
              ↑
              这 C 个 SM 在 wait_ready 期间"空转"（warp 在自旋），
              但 SM warp slot 被占，GEMM 无法进入这些 SM

  ---
  六、结论

  ┌───────────────────────────────────────────┬────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  │                   结论                    │                                                        说明                                                        │
  ├───────────────────────────────────────────┼────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ 通信 kernel 会实际持续占据其 SM           │ Persistent block + 自旋等待，CTA 不会中途退出                                                                      │
  ├───────────────────────────────────────────┼────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ 不是 CUDA 硬件强制的独占                  │ GPU 无 SM 级独占机制，但 GEMM 主动让出 SM                                                                          │
  ├───────────────────────────────────────────┼────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ 通过 sm_margin + num_comm_sm 实现软性分区 │ hw_info.sm_count = total - margin - num_comm_sm，让 GEMM PersistentScheduler 不覆盖那些 SM                         │
  ├───────────────────────────────────────────┼────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ 自旋阶段"浪费"SM 算力                     │ 所有 warp 在 ld.global.acquire.sys.b32 上自旋，SM 无有效计算，但这是设计代价（换取 tile-level overlap 的同步精度） │
  ├───────────────────────────────────────────┼────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
  │ 不需要使用 SM 的全部硬件资源              │ 无 shared memory，寄存器少，occupancy 高；但由于自旋，多个 comm block 共享一个 SM 实际无收益                       │
  └───────────────────────────────────────────┴────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
