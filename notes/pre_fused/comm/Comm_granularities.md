## 一、通信粒度的核心：两套 Tiling 的解耦与映射 + scheduling 粒度

整个融合算子中，通信粒度通过两层 `Tiling` 体系来表达，两者独立定义、通过 `wait_ready()` 中的坐标变换连接


  - `producer ready 粒度`：按 GEMM tile，也就是 tile_m × tile_n。一个 barrier flag 对应一个 GEMM CTA tile。这个粒度由 CUTLASS 选出来的 hparams.tile_shape() 决定，在 gemm_v3_pre_attn_a2a_transpose_kernel.hpp:269 和实际 ready 发布实现 sm90_evt.hpp:195 里体现。

  - `consumer copy 粒度`：按 qkv-pack 通信 tile，也就是 TILE_S=256 个 seq、TILE_NH=4 个线性 head、整条 head_dim 一次搬运。在 gemm_all2all_transpose.cc:428 和 pre_attn_qkv_pack_a2a_impls.cu:233 里体现。

  - `scheduling 粒度`：num_comm_sm 只控制多少 CTA 去分摊这些 tile，不决定数据 tile 形状。在 pre_attn_qkv_pack_a2a_impls.cu:277 里体现。


`两套 tiling 之所以能独立设计，关键在于 barrier 作为中间适配层——consumer`: `通信 kennel 不需要按 producer 的 tile 粒度来工作`，它只需要知道"我想读的这块数据，对应 producer 的哪些 tile？那些 tile 都 ready 了吗？"



### 1.1、 relation 

这条 pre-fused 路径“融合”的不是 all_to_all 数据搬运本身，而是“producer tile 已经可读”的 ready 发布动作被融合进了 epilogue；真正的 pull + transpose 仍是独立通信 kernel.

    - Sm90AuxSetReady.md:11 讲的是 producer 侧的 tile-ready 发布
    - wait_ready_and_pull_tile_to_local.md:84 讲的是 consumer 侧如何把自己的 tile 映射回 producer barrier 网格



### 1.2、第一层：GEMM Tile = Barrier 粒度（生产者侧）

第一层：GEMM Tile = Barrier 粒度（生产者侧）

#### 在哪里定义

 gemm_all2all_transpose.cc:541
 auto [tile_m, tile_n, _] = hparams.tile_shape();
 从 CUTLASS 的 hparams 中提取 GEMM CTA tile 尺寸。这个 (tile_m, tile_n) 就是 barrier 网格的基本单位。

 gemm_all2all_transpose.cc:630-631（A2ATranspose 路径）
 tile_m,  // m_per_barrier
 tile_n,  // n_per_barrier
 gemm_all2all_transpose.cc:644-645（QKVPack 路径）
 tile_m,  // m_per_barrier
 tile_n,  // n_per_barrier
 两条路径都把 tile_m / tile_n 原样传给通信 kernel，让消费侧知道 barrier 粒度。


#### 在哪里发布

 gemm_v3_pre_attn_a2a_transpose_kernel.hpp:107-119
 auto select_evt_final = []() {
   using AuxSetReadyType = Sm90AuxSetReady<...>;
   return make_declval<Sm90EVT<AuxSetReadyType, EVT_D>>();
 };
 EVT_D 是纯计算路径，Sm90AuxSetReady 包在外层，在每个 CTA tile 的 D-store 完成后执行副作用。

 gemm_v3_pre_attn_a2a_transpose_kernel.hpp:224
 {.barrier_ptr_aux = ptr_barriers[args.rank]}
 GEMM kernel 只拿本 rank 的 barrier 指针，不涉及远端。

 sm90_evt.hpp（Sm90AuxSetReady::end()）核心流程：
 1. 根据 (m_tile, n_tile) CTA 坐标，用 row-major flatten 算出 tile_idx
 2. tma_store_wait<0>() — 等 TMA store 真正完成（不只是 issued）
 3. Barrier::arrive_inc(barrier_ptr, thread_idx, tile_idx) — 发布 ready flag

 结论：barrier 粒度 = 一个 GEMM CTA tile（tile_m × tile_n），每个 CTA 的 D 写回完成后触发一个 flag。



### 1.3、 第二层：通信 Kernel Tile（消费者侧）

gemm_all2all_transpose.cc:428-429
```
 constexpr int32_t TILE_S = 256;   // 通信 kernel 的 seq 切分粒度
 constexpr int32_t TILE_NH = 4;    // 通信 kernel 的 head 切分粒度
```
 这两个常量和 GEMM 的 tile_m / tile_n 是完全独立的两套切分。

pre_attn_qkv_pack_a2a_impls.cu:233-259 [get_tile_info()]：

  - `将线性 tile 编号解码为 PreAttnQKVPackA2ATileInfo { bs_idx, seq_begin, seq_end, nh_begin, nh_end }。通信 kernel 按这个 tile 为单位调度每个 block 的工作`。

 ---
 `关键桥梁：wait_ready() 中的三步坐标变换`



## 二、通信 和 计算 kernel 的 2-steam pipeline

  GEMM stream:  [barrier_reset] [event_record] [GEMM kernel ...]
                                       ↑                  ↓ 
                                ready_event_          产生 tile-ready flags
                                       ↓
  comm stream:  [wait_event] -------> [CUStreamWaitValue] [comm kernel]
                (CPU-side gate)        (GPU-side gate)      (内部 wait_ready())




## 三、`核心约束：head_dim 必须整条搬运，因为转置操作的原子单位是一个 head 的全部 dim 数据`



！！！！ `应该把 GEMM 计算的 tile size` 和 `通信 kernel 部分的 Tile` 看作是在 `原本 GEMM Kernel 的 epilogue 和 mainloop` 的 `各自的 pipeline tile design 的基础上` ， 进一步考虑，`需要实现的分布式转置中，必要的写入最小粒度`
例如转置操作的原子单位是一个 head 的全部 dim 数据 `TILE_S=256 seq × TILE_NH=4 heads × 全 head_dim` 这样的考量而设计的


 一、关键前提：两套 Tiling 的解耦

 整个融合算子中存在两套完全独立的切分体系：

 ┌───────────────────┬───────────────┬────────────────────────────────────────────────┬──────────────────────────────────────────────────────┐
 │       层级        │     名称      │                      粒度                      │                       定义位置                       │
 ├───────────────────┼───────────────┼────────────────────────────────────────────────┼──────────────────────────────────────────────────────┤
 │ 生产者（GEMM 侧） │ GEMM CTA Tile │ tile_m × tile_n（如 128×128）                  │ hparams.tile_shape() → gemm_all2all_transpose.cc:542 │
 ├───────────────────┼───────────────┼────────────────────────────────────────────────┼──────────────────────────────────────────────────────┤
 │ 消费者（通信侧）  │ 通信 Tile     │ TILE_S=256 seq × TILE_NH=4 heads × 全 head_dim │ gemm_all2all_transpose.cc:428-429                    │
 └───────────────────┴───────────────┴────────────────────────────────────────────────┴──────────────────────────────────────────────────────┘

#### ！！注意，这里 `head_dim 整条一起搬, 可能是为了考虑，方便 TMA 描述符的创建` 考虑一下

#### Barrier 是中间适配层

Producer 按 `GEMM CTA tile 粒度发布 barrier flag`，`Consumer 按自己的通信 tile 粒度拉取数据`。`两者不需要一一对应`，`因为 wait_ready() 会做坐标变换`：

```
Consumer Tile (通信粒度)
⬇️ 坐标映射
覆盖了 Producer 空间中的一个矩形区域
⬇️ 除以 m_per_barrier / n_per_barrier
对应 Barrier 网格中的一个矩形子集
⬇️ 轮询所有 flag
确认所有覆盖到的 GEMM tile 都已 ready
```


`一个通信 tile 可能跨越多个 GEMM tile，也可能只覆盖一个 GEMM tile 的一部分`。
但因为 barrier 发布是按 GEMM tile 为原子单位的，`通信侧只能按 GEMM tile 的粒度去等待`——如果一个通信 tile 只需要某个 GEMM tile 的一部分数据，它仍然要等整个 GEMM tile 都 ready 才能读。


这是正确的，因为 barrier flag 代表的是：“这个 CTA tile 的 TMA store 已完成”。



### 3.1、`通过 Barrier 设计拆分的 Communication kernel 的 Pull 模式存在的问题`：

* **调度顺序**：GEMM CTA 的 `persistent`/`streamK` scheduler 决定 `CTA(m,n)` 的执行顺序，不一定是行优先。
* **独立处理**：通信 kernel 对每个 tile 独立 `wait_ready()`，谁先 ready 就先处理谁。
* **启动延迟**：如果 GEMM 正好按行优先执行，通信侧的 `TILE_S=256` 需要等 2 行的 GEMM tile 都完成才能开始——所以，**通信 tile 越大，pipeline 启动延迟越高**。
* **同步开销**：但 tile 太小会导致 `wait_ready()` 调用过于频繁，每次调用都有 `__syncthreads()` 开销。



## 四、理解 `head_dim 必须整条搬运的根本原因`

### 1. 转置不动 head_dim 维度

  `输入布局是 [seq, nheads × head_dim]（heads 展平`，`输出布局是 [nheads, seq, head_dim]`。
  `转置只重排 seq 和 nheads 两个外层维度的交织方式`，`每个 head 内部的 head_dim个元素的顺序和连续性完全不变`。head_dim 天然是"不动"的最内层块。



### 2. 索引分解公式的数学前提

pull_tile_to_local() 的循环（两条路径结构相同）：

```
  nelems = tile_nh * tile_seq * vec_head_dim;
  for (i = tid; i < nelems; i += num_threads) {
      seq_idx = i / (vec_head_dim * tile_nh);           // 最外层
      nh_idx  = (...) / vec_head_dim;                    // 中间层
      hd_idx  = i % vec_head_dim;                        // 最内层：始终 [0, vec_head_dim)
  }
```

`hd_idx 恒为 [0, vec_head_dim) 覆盖整个 head，nh_idx 是整数 head 索引`。如果 tile 只包含某个 head 的一半 dim 元素，nh_idx 就会被错误地加 1 —— 因为除数 vec_head_dim 始终是完整 head的长度，不存在 "半个 head" 的分解逻辑。



### 3. 地址公式的依赖

  输入和输出的地址公式都是 base + nh_idx * vec_head_dim + hd_idx。vec_head_dim 同时是 head 之间的步长 和 head 内的遍历范围。切断 head_dim 会导致步长和实际遍历范围不匹配，数据写到错误位置。



### 4. 向量化和 tile 对齐的强制保证

  - uint4（128-bit）向量化：head_dim % PACK_SIZE == 0 确保整除不越界

  - A2ATranspose 路径：TILE_N = ceil(512/hd) * hd（显式对齐），FLUX_CHECK(TILE_N % head_dim == 0)

  - get_tile_info() 中 nh_begin = n_begin / head_dim——整除要求 tile 边界必须落在 head 边界上

  - QKVPack 路径：直接用 TILE_NH = 4（head 数量），天然保证不切断 head


结论：head_dim 不可切分不是一个可选的优化，而是索引分解公式、地址计算公式、向量化对齐、tile 边界定义的共同数学前提。违反这个前提会导致地址错位、数据搬到错误位置、访存越界。



## 五、理解这里的 PULL 逻辑，GEMM kernel 不需要计算要写入的位置，而是


融合的 `Prologue`，即 `“开始通信”的触发条件不是“整个 GEMM 结束”，而是“GEMM 先完整产出一个预先约定好的 producer-ready block，然后通信侧再按自己的 copy tile 去消费”`



