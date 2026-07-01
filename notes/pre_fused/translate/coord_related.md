  二、这部分“coord 计算”到底是什么，不是什么

  - 它是 producer GEMM tile coord -> local barrier slot 的转换，不是 global element coord -> peer dst addr 的转换。
  - 输入不是 m_global/n_global，而是 epilogue 框架已经给你的 CTA tile 坐标 tile_coord_mnl.(m,n)。
  - 输出不是 dst_rank/dst_offset，而是一个本地整数 tile_idx。
  - 所以如果你只想“单独迁移等价 Sm90AuxSetReady”，最小必要状态只有：M,N,TM,TN, tile_m_idx, tile_n_idx, barrier_ptr, thread_idx。

  可以把它抽象成下面这个独立模块：

  struct ProducerBarrierGrid {
    int m_tiles;
    int n_tiles;

    __device__ int flatten(int tile_m_idx, int tile_n_idx) const {
      return tile_m_idx * n_tiles + tile_n_idx;
    }
  };

  struct ReadyPublishContext {
    int* barrier_ptr;
    int thread_idx;
    ProducerBarrierGrid grid;
    int tile_m_idx;
    int tile_n_idx;
  };

    tma_store_wait<0>();
    SystemBarrier::arrive_inc(ctx.barrier_ptr, ctx.thread_idx,
                              ctx.grid.flatten(ctx.tile_m_idx, ctx.tile_n_idx), 1);
  PeerWriteCoordMapper 或 DstLayoutMapper，不要和 ReadyPublisher 混在一起。

  它的职责应该是：

  - decode_producer_mn(m_global, n_global) -> {bs_idx, seq_global, input_nh, hd}
  - map_a2a_dst(...) -> {dst_rank, dst_local_nh, dst_offset}
  - map_qkv_dst(...) -> {buf_kind, dst_rank, dst_local_nh, dst_offset}
  - 如果要写目标 barrier，再额外做 dst_tile_id 计算。这个思路更接近 post-attn push 路径里 post_attn_a2a_transpose_impls.cu:138 的 dst_tile_idx 组织，而不是当前 pre-attn 的
    Sm90AuxSetReady。

  所以迁移时最稳的代码架构是 4 个文件：

  - producer_barrier_protocol.hpp
    只放 m_tiles/n_tiles、flatten()、barrier workspace size。
  - epilogue_ready_callback.hpp
    只放 Arguments/Params/Context/end()，等价 Sm90AuxSetReady。
  - consumer_barrier_mapper.hpp
    放 wait_ready() 里 comm tile 到 producer barrier 矩形的逆映射。
  - peer_write_coord_mapper.hpp
    只在你未来真的做 push-style epilogue 或目标 barrier 时使用，承接 code_arch.md 2.1 的那组公式。