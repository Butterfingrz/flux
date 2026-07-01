## 一、  3 层映射

  1. 通信 kernel 先把一个 linear_tile_idx 解码成“输出逻辑 tile”
  2. wait_ready() 再把这个输出 tile 反投影到“生产者 GEMM 的二维 M x N 平面”
  3. 最后把这个 M x N 子矩形映射到 barrier tile 网格，等待所有相交的 GEMM CTA flag 变成 ready

  关键代码：
  src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:90
  src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:233
  src/gemm_a2a_transpose/ths_op/gemm_all2all_transpose.cc:387
  src/gemm_a2a_transpose/gemm_v3_pre_attn_a2a_transpose_kernel.hpp:270
  src/gemm_a2a_transpose/sm90_evt.hpp:229

  整体模型

  对某个 remote_rank，通信 kernel 要从它的 GEMM 输出里拉一块数据。那个 GEMM 输出可以抽象成一个二维矩阵：

  D_remote shape =
    M: bs * local_seq_len_remote_rank
    N: world_size * (local_q_nheads + local_k_nheads + local_v_nheads) * head_dim

  而通信 kernel 自己处理的 tile 是逻辑 3D 视图：

  (bs_idx, [seq_begin, seq_end), [nh_begin, nh_end), [0, head_dim))

  wait_ready() 做的事，就是把这个逻辑 3D tile 映射回 D_remote 上覆盖到的 M/N 区间，然后等待这些区间所跨到的所有 producer GEMM tile flag。

  1. 参数是怎么传进来的

  参数链路是：

  - GEMM 侧先从 hparams 里取出 tile_m/tile_n，作为 producer barrier 粒度，见 src/gemm_a2a_transpose/ths_op/gemm_all2all_transpose.cc:541。
  - 这两个值被原样传进 qkv_pack_a2a_impl(..., m_per_barrier, n_per_barrier, ...)，见 src/gemm_a2a_transpose/ths_op/gemm_all2all_transpose.cc:635。
  - qkv_pack_a2a_impl() 组装 PreAttnQKVPackA2AParams，其中固定设置 TILE_S = 256、TILE_NH = 4，并把 barrier_ptrs、cusum_seq_lens 一起塞进去，见 src/gemm_a2a_transpose/ths_op/
    gemm_all2all_transpose.cc:428。
  - GEMM kernel 自己会在 epilogue 结束后按 (m_tile, n_tile) 把对应 barrier flag 置 ready。一个 flag 对应一个 GEMM CTA tile，见 src/gemm_a2a_transpose/
    gemm_v3_pre_attn_a2a_transpose_kernel.hpp:275 和 src/gemm_a2a_transpose/sm90_evt.hpp:231。

  这些参数里，和 wait_ready() 直接相关的含义是：

  - remote_rank: 当前要拉取哪一个生产者 rank 的 GEMM 输出
  - rank: 当前消费者自己是谁
  - cusum_seq_lens: 每个 rank 拥有的 seq 段前缀和，用来把全局 seq 下标还原成 remote_rank 本地下标
  - local_q_nheads/local_k_nheads/local_v_nheads: 输出逻辑 head 轴的三段长度
  - head_dim: 每个 head 的宽度，把 head index 变成 GEMM N 坐标
  - m_per_barrier/n_per_barrier: producer GEMM barrier 的粒度，本质上就是 GEMM tile 的 M/N 大小
  - barrier_ptrs[remote_rank]: 指向 remote_rank 自己的 barrier buffer；消费者要等的就是它
  - TILE_S/TILE_NH: 通信 kernel 的 tile 形状，只影响 tile_info 的切分，不改变 barrier 粒度
  - skip_barrier: 为 true 时直接跳过等待，要求调用方自己保证 GEMM 输出已可读

  2. 输出 tile 是怎么解码出来的

  get_tile_info() 把 linear_tile_idx 解成：

  {bs_idx, seq_begin + offset_seq, seq_end + offset_seq, nh_begin, nh_end}

  见 src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:233。

  这里要注意两点：

  - seq_begin/seq_end 被加了 offset_seq = cusum_seq_lens[remote_rank]，所以它们是“全局 seq 坐标”
  - nh_begin/nh_end 不是物理输入 buffer 的 head 坐标，而是输出逻辑里的线性 head 坐标：
    [Q local heads][K local heads][V local heads]

  3. wait_ready() 里 M 坐标怎么计算

  代码是：

  producer_m_begin = bs_idx * local_seq_len_remote_rank + seq_begin - seq_offset_remote_rank;
  producer_m_end   = bs_idx * local_seq_len_remote_rank + seq_end   - seq_offset_remote_rank;

  见 src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:102。

  它的含义非常直接：

  - producer GEMM 的 M 轴是 [bs, local_seq_len_remote_rank] flatten 之后的结果
  - tile_info.seq_* 是全局 seq 坐标
  - 先减掉 cusum_seq_lens[remote_rank]，把全局 seq 还原成这个 remote_rank 的本地 seq 下标
  - 再加上 bs_idx * local_seq_len_remote_rank，得到该 batch 在 producer GEMM 平面上的实际行号

  所以 M 映射是精确的，不是近似。

  4. wait_ready() 里 N 坐标怎么计算

  关键函数是：

  input_nh_idx =
    out_nh_idx + rank * local_out_nheads + local_nheads_offset * world_size;

  见 src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:71。

  这里最重要的点是：N 映射用的是当前消费者 rank，不是 remote_rank。

  原因是：

  - remote_rank 决定“序列哪一段”来自谁，所以它影响 M
  - 但 producer 的 GEMM 输出 N 轴里，放的是“所有 SP rank 的 Q/K/V head 切片”
  - 当前消费者只想拿属于“自己这个 rank”的那一段 head，所以 N 轴选择必须用 params.rank

  把这个映射展开，就是一个分段函数：

  f(x) = x + rank * local_q_nheads
         if x in Q 段

  f(x) = (x - local_q_nheads)
         + rank * local_k_nheads
         + local_q_nheads * world_size
         if x in K 段

  f(x) = (x - local_q_nheads - local_k_nheads)
         + rank * local_v_nheads
         + (local_q_nheads + local_k_nheads) * world_size
         if x in V 段

  然后 GEMM N 坐标就是：

  producer_n_begin = f(nh_begin) * head_dim
  producer_n_end   = f(nh_end)   * head_dim

  这和后面的真实读取地址完全一致，见 src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:205。

  5. 从 M/N 子矩形到 barrier 矩形

  因为 seq_end 和 nh_end 都是右开区间，所以 barrier 终点要用 end - 1：

  barrier_m_begin = producer_m_begin / m_per_barrier;
  barrier_m_end   = (producer_m_end - 1) / m_per_barrier;
  barrier_n_begin = producer_n_begin / n_per_barrier;
  barrier_n_end   = (producer_n_end - 1) / n_per_barrier;

  见 src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:124。

  每一行有多少个 barrier tile：

  num_barriers_per_row =

  这正好对应 producer GEMM 的 N 总宽度按 n_per_barrier 分块后的 tile 数。

  最终 flag 地址：

  flag_ptr = barrier_ptr
           + barrier_m * num_barriers_per_row
           + barrier_n;

  这和 producer 侧 Sm90AuxSetReady::end() 的 row-major flatten 是一一对应的，producer 端也是按 (m_tile, n_tile) 生成线性 tile_idx，见 src/gemm_a2a_transpose/
  sm90_evt.hpp:237。

  6. 一个很关键的细节：wait_ready() 的 N 等待有时是保守的，不是最小的

  TILE_NH 固定是 4，但 Q/K/V 三段边界不一定按 4 对齐。
  所以一个通信 tile 可能跨越 Q/K 或 K/V 边界。

  这时，实际需要的 producer N 位置是“多个分段区间的并集”；但 wait_ready() 只用 nh_begin 和 nh_end 算了一个包围它们的连续区间 [f(begin), f(end))。

  结果是：

  - 不会漏等，正确性没问题
  - 但可能会多等一些无关的 producer GEMM tile，属于保守等待，牺牲一点 overlap

  这是这段实现里最容易忽略、但最值得注意的地方。

  7. 这段逻辑一句话概括

  wait_ready() 不是在等“这个输出 tile 对应的一个 producer tile”，而是在等：