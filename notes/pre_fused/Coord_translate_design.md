## 深入分析：GEMM Tile 坐标如何映射到 Barrier 位置，以及通信 Kernel 如何反向映射

这个问题的核心在于理解一个**双向坐标映射**系统：Producer（GEMM）侧如何**写入** barrier，Consumer（通信 kernel）侧如何**读取**同一个 barrier。两者使用完全不同的坐标体系，但通过 barrier 网格作为中间层实现了解耦。

---

### 第一步：GEMM 侧如何根据 Tile 坐标写入 Barrier

**答案：是的，坐标直接来自 CUTLASS 的 Tile Scheduler。** 完整数据流如下：

#### 1.1 Tile Scheduler 产生 `(M_idx, N_idx, L_idx)`

CUTLASS 的 `PersistentScheduler`（或 `StreamKScheduler`）在 kernel 启动时，根据 `blockIdx` 和 cluster 配置，将每个 CTA 映射到一个 `WorkTileInfo` 结构体：

```cpp
// 3rdparty/cutlass/include/cutlass/gemm/kernel/sm90_tile_scheduler.hpp
struct WorkTileInfo {
  int32_t M_idx = 0;   // tile 在 M 维度的网格索引
  int32_t N_idx = 0;   // tile 在 N 维度的网格索引
  int32_t L_idx = 0;   // batch 维度索引
};
```

Persistent Scheduler 的核心逻辑是通过 `divmod` 运算，将线性的 block ID 拆解为 `(M_idx, N_idx, L_idx)`，并可能附加 swizzle 和 raster order（沿 M 或 N 优先遍历）。**关键：这个调度顺序不一定是行优先的**，这也是为什么通信 kernel 必须独立轮询每个 barrier flag，不能假设 tile 按固定顺序完成。

#### 1.2 Kernel 主循环：Scheduler -> `blk_coord`

在 `sm90_gemm_tma_warpspecialized_cooperative.hpp:705-710`，Consumer warp group 的主循环中：

```cpp
while (work_tile_info.is_valid()) {
    auto m_coord = idx2crd(work_tile_info.M_idx, shape<2>(gA_mkl));  // M_idx -> m 坐标
    auto n_coord = idx2crd(work_tile_info.N_idx, shape<2>(gB_nkl));  // N_idx -> n 坐标
    auto l_coord = idx2crd(work_tile_info.L_idx, shape<4>(gB_nkl));  // L_idx -> l 坐标
    auto blk_coord = make_coord(m_coord, n_coord, _, l_coord);       // 组装 4-tuple
```

`idx2crd()` 在规则 tiling 下就是恒等映射（直接返回 index）。**这里的 `m_coord` 和 `n_coord` 就是当前 CTA 在 GEMM 输出矩阵 tile 网格中的行列索引。**

#### 1.3 主循环 -> Epilogue -> Fusion Callbacks

同一函数的 757-764 行，epilogue store 接收 `blk_coord`：

```cpp
collective_epilogue.store(
    ...,
    problem_shape_MNKL,  // (M, N, K, L) 全局 problem 尺寸
    blk_shape,
    blk_coord,           // <- (m, n, _, l) tile 坐标就这样传下去
    accumulators,
    ...);
```

Epilogue collective（`sm90_epilogue_tma_warpspecialized.hpp:685-699`）将 `tile_coord_mnkl` 打包进 `ConsumerStoreArgs`，再传给 fusion callbacks：

```cpp
auto cst_args = ConsumerStoreArgs(
    problem_shape_mnkl,
    CtaTileMNK{},
    tile_coord_mnkl,  // <- 就是从 scheduler 来的 blk_coord
    ...);
auto cst_callbacks = fusion_callbacks.get_consumer_store_callbacks<RefSrc>(cst_args);
```

#### 1.4 `Sm90AuxSetReady::get_consumer_store_callbacks()` 提取坐标

在项目自定义的 `sm90_evt.hpp:249-265`：

```cpp
auto [m, n, k, l] = args.tile_coord_mnkl;  // 从 cst_args 中解出 (m, n) tile 坐标

return ConsumerStoreCallbacks(
    params_ptr,
    args.thread_idx,
    make_tuple(int32_t(M), int32_t(N), int32_t(L)),       // problem shape
    make_tuple(int32_t(m), int32_t(n), int32_t(l)),        // tile 坐标
    static_cast<Barrier *>(nullptr));
```

#### 1.5 `ConsumerStoreCallbacks` 构造函数：建立 `tile_layout`

在 `sm90_evt.hpp:196-211`：

```cpp
ConsumerStoreCallbacks(..., tuple<int32_t,int32_t,int32_t> tile_coord_mnl, ...) {
    auto [M, N, L] = problem_shape_mnl;
    int m_tiles = ceil_div(M, size<0>(TileShape{}));   // GEMM 输出矩阵在 M 方向有多少个 tile
    int n_tiles = ceil_div(N, size<1>(TileShape{}));   // GEMM 输出矩阵在 N 方向有多少个 tile
    tile_layout = make_layout(
        make_shape(m_tiles, n_tiles),
        make_stride(n_tiles, 1));  // row-major layout: stride = (n_tiles, 1)
}
```

这里 `TileShape` 就是 GEMM 的 `(tile_m, tile_n, tile_k)`（例如 128x128x64）。`tile_layout` 建立了一个 **row-major 的 2D -> 1D 映射**：`tile_idx = m * n_tiles + n`。

#### 1.6 `end()` 函数：根据坐标写入 Barrier

`sm90_evt.hpp:230-241`，这是最关键的函数——**在每个 CTA tile 的 D 写回完成后执行**：

```cpp
CUTLASS_DEVICE void end() {
    auto [m, n, _] = tile_coord_mnl;
    if (m >= size<0>(tile_layout.shape()) or n >= size<1>(tile_layout.shape())) {
        return;  // 越界保护（可能发生在 padding tile）
    }
    int tile_idx = tile_layout(m, n);                    // (1) row-major flatten: m * n_tiles + n
    tma_store_wait<0>();                                 // (2) 等 TMA store 真正完成
    Barrier::arrive_inc(params_ptr->barrier_ptr, thread_idx, tile_idx);  // (3) 写 flag
}
```

`Barrier::arrive_inc`（`barrier.h:183-193`）的实现：

```cpp
static void arrive_inc(void *lock_ptr, int thread_idx, int flag_idx, int val = 1) {
    T* flag_ptr = reinterpret_cast<T*>(lock_ptr) + flag_idx;  // barrier_ptr + tile_idx
    Sync::sync();          // named barrier sync: 同一 CTA 内所有线程对齐
    if (thread_idx == 0) {
        red_release(flag_ptr, val);  // fence.acq_rel.sys + red.relaxed.sys.global.add
    }
}
```

**只有 thread 0 执行原子写，确保同一个 flag 不会被写多次。** `red_release` 使用 system-scope release 语义，保证数据写入（D store）先于 flag 更新对其他 GPU 可见。

---

### 第二步：通信 Kernel 如何反向映射到同一个 Barrier 网格

通信 kernel 使用**完全不同的 tiling**，但通过坐标变换映射回同一个 barrier 网格。

#### 2.1 通信 Kernel 的 Tile 定义

在 `gemm_all2all_transpose.cc:345-378`（A2ATranspose 路径）和 `gemm_all2all_transpose.cc:428-429`（QKVPack 路径），host 端同时传入**两套 tile 参数**：

```cpp
// A2ATranspose 路径
const int32_t TILE_M = ceil(128 / head_dim) * head_dim;   // 通信 tile（>=128, head_dim 对齐）
const int32_t TILE_N = ceil(512 / head_dim) * head_dim;   // 通信 tile（>=512, head_dim 对齐）

PreAttnAll2AllTransposeParam param = {
    .m_per_barrier = m_per_barrier,  // = GEMM tile_m（来自 hparams.tile_shape()）
    .n_per_barrier = n_per_barrier,  // = GEMM tile_n
    .TILE_M = TILE_M,               // 通信侧自己的 tile
    .TILE_N = TILE_N,
};
```

```cpp
// QKVPack 路径
constexpr int32_t TILE_S = 256;   // 通信侧 seq tile
constexpr int32_t TILE_NH = 4;    // 通信侧 head tile

PreAttnQKVPackA2AParams params = {
    .m_per_barrier = m_per_barrier,  // = GEMM tile_m
    .n_per_barrier = n_per_barrier,  // = GEMM tile_n
    .TILE_S = TILE_S,
    .TILE_NH = TILE_NH,
};
```

这两套 tile 参数 (`m_per_barrier`/`n_per_barrier` vs `TILE_M`/`TILE_N`) 就是文档中所说的"两套 Tiling 的解耦"。

#### 2.2 `wait_ready()` 的四层坐标变换

以 `pre_attn_a2a_transpose_impls.cu:64-110` 为例：

**第一层：通信 tile 的 seq 范围 -> Producer GEMM 的 M 坐标**

```cpp
int32_t producer_m_begin = tile_info.bs_idx * param.local_seq_len
                         + tile_info.seq_begin
                         - remote_rank * param.local_seq_len;
int32_t producer_m_end   = tile_info.bs_idx * param.local_seq_len
                         + tile_info.seq_end
                         - remote_rank * param.local_seq_len;
```

通信 kernel 要读的是全局 seq 的 `[seq_begin, seq_end)` 段。减去 `remote_rank * local_seq_len` 是因为 producer 的 GEMM 只覆盖它自己的 local_seq 段，所以需要转换成 producer 本地的 M 偏移。

**第二层：通信 tile 的 head 范围 -> Producer GEMM 的 N 坐标**

```cpp
int32_t producer_n_begin = (tile_info.nh_begin + param.rank * param.local_nheads) * param.head_dim;
int32_t producer_n_end   = (tile_info.nh_end   + param.rank * param.local_nheads) * param.head_dim;
```

Consumer 要拉取的是自己 rank 的 head 子集。`tile_info.nh_begin/end` 是 local head index，加上 `rank * local_nheads` 变成全局 head index，再乘以 `head_dim` 得到 N 轴的像素坐标。

**第三层：Producer M/N 像素坐标 -> Barrier 网格索引**

```cpp
int32_t barrier_m_begin = producer_m_begin / param.m_per_barrier;
int32_t barrier_m_end   = (producer_m_end - 1) / param.m_per_barrier;
int32_t barrier_n_begin = producer_n_begin / param.n_per_barrier;
int32_t barrier_n_end   = (producer_n_end - 1) / param.n_per_barrier;
```

整除以 `m_per_barrier`（= GEMM `tile_m`）和 `n_per_barrier`（= GEMM `tile_n`），就映射回了 **GEMM epilogue 中 `end()` 使用的同一个 barrier 网格**。

**第四层：轮询矩形区域内所有 flag**

```cpp
int32_t num_barriers_per_row = ceil_div(
    param.local_nheads * param.head_dim * param.world_size, param.n_per_barrier);
int32_t *barrier_ptr = (int32_t *)param.barrier_ptrs[remote_rank];

int32_t num_barriers = (barrier_m_end - barrier_m_begin + 1) * (barrier_n_end - barrier_n_begin + 1);
for (int32_t i = threadIdx.x; i < num_barriers; i += blockDim.x) {
    int32_t m_idx = i / (barrier_n_end - barrier_n_begin + 1);
    int32_t n_idx = i % (barrier_n_end - barrier_n_begin + 1);
    int32_t *flag_ptr = barrier_ptr
                      + (m_idx + barrier_m_begin) * num_barriers_per_row
                      + n_idx + barrier_n_begin;
    while (ld_acquire(flag_ptr) != 1) {}  // system-scope acquire spin
}
__syncthreads();
```

Block 内所有线程**并行轮询**覆盖区域内的所有 barrier flag。`ld_acquire` 使用 `ld.global.acquire.sys.b32` 指令，与 producer 侧的 `red_release`（`fence.acq_rel.sys`）配对，保证看到 flag=1 后一定能看到完整的 tile 数据。

---

### 坐标一致性的数学验证

Producer 侧 `end()` 写 barrier 的地址计算：
```
flag_addr = barrier_ptr + tile_layout(m, n) = barrier_ptr + m * n_tiles + n
```
其中 `n_tiles = ceil_div(N, tile_n)`，而 `N = nheads_total * head_dim = local_nheads * world_size * head_dim`。

Consumer 侧 `wait_ready()` 读 barrier 的地址计算：
```
flag_addr = barrier_ptr + barrier_m * num_barriers_per_row + barrier_n
```

其中 `num_barriers_per_row = ceil_div(local_nheads * head_dim * world_size, n_per_barrier) = ceil_div(N, tile_n) = n_tiles`。

**两者完全一致**：`n_tiles == num_barriers_per_row`，所以 producer 写的 `barrier_ptr[m * n_tiles + n]` 和 consumer 读的 `barrier_ptr[barrier_m * num_barriers_per_row + barrier_n]` 指向同一个 flag。

---

### 总结：完整的坐标流

```
+---------------------------------------------------------------------+
| GEMM Tile Scheduler (PersistentScheduler / StreamK)                 |
|   blockIdx -> divmod/swizzle -> WorkTileInfo { M_idx, N_idx, L_idx }|
+----------------------------+----------------------------------------+
                             | idx2crd()
                             v
+--------------------------------------------------+
| blk_coord = make_coord(m_coord, n_coord, _, l)   |
| 即 GEMM 输出矩阵的 tile 网格坐标 (m, n)          |
+----------------------------+---------------------+
                             | collective_epilogue.store()
                             v
+--------------------------------------------------+
| ConsumerStoreArgs { tile_coord_mnkl = (m,n,k,l) } |
+----------------------------+---------------------+
                             | get_consumer_store_callbacks()
                             v
+----------------------------------------------------------+
| Sm90AuxSetReady::ConsumerStoreCallbacks 构造函数:         |
|   tile_layout = row_major(m_tiles, n_tiles)              |
|   tile_coord_mnl = (m, n, l)                             |
+----------------------------+-----------------------------+
                             | end() 被调用
                             v
+----------------------------------------------------------+
| tile_idx = tile_layout(m, n) = m * n_tiles + n           |
| tma_store_wait<0>()       <- 数据真正落入 global memory   |
| Barrier::arrive_inc(barrier_ptr, tid, tile_idx)          |
|   -> barrier_ptr[tile_idx] = 1 (release 语义)            |
+----------------------------------------------------------+
                             ||
           === Barrier Buffer (NVSHMEM 对称显存) ===
                             ||
+----------------------------------------------------------+
| 通信 Kernel wait_ready():                                |
|   comm_tile -> producer_m/n -> barrier_m/n               |
|                           (/ m/n_per_barrier)            |
|   flag_addr = barrier_ptr[barrier_m * n_tiles + barrier_n]|
|   while (ld_acquire(flag_addr) != 1) {}  (acquire 语义)  |
+----------------------------------------------------------+
```

关键设计点：

1. **GEMM kernel 不感知通信**：它只管计算每个 tile、写回数据、然后在 epilogue 中根据**自己的 tile scheduler 给出的 (m, n) 坐标**写一个 flag。GEMM kernel 甚至不知道有通信 kernel 的存在。

2. **坐标来源是 Tile Scheduler**：`(m, n)` 不是手工计算的，而是 CUTLASS 的 `PersistentScheduler` 或 `StreamKScheduler` 根据 block ID 和 raster order 自动产生的。这意味着 tile 的完成顺序取决于 scheduler 的遍历策略（可能是 AlongM、AlongN、或带 swizzle 的），通信 kernel 无法预测顺序，只能通过轮询 flag 来感知。

3. **两套 Tiling 通过 Barrier 网格解耦**：Producer 按 GEMM tile 粒度发 flag，Consumer 按通信 tile 粒度拉数据。一个通信 tile 可能覆盖多个 GEMM tile（需要等多个 flag），也可能只覆盖一个 GEMM tile 的一部分（但仍需等整个 GEMM tile ready）。坐标变换的核心就是**整除以 `m_per_barrier` / `n_per_barrier`**。
