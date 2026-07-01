# SM 资源分配机制：Producer GEMM 与 Consumer 通信 kernel 的 SM 分区

## 核心思路：协作式软分区，而非硬件隔离

Flux 采用的不是 CUDA MPS 或 MIG 之类的硬件级 SM 分区，而是一种 **协作式软分区（cooperative soft partitioning）** 策略：

- GEMM kernel 通过 CUTLASS persistent scheduler **主动让出** 一部分 SM
- 通信 kernel 只 launch 恰好占满让出 SM 数量的 block
- 高优先级 stream 确保通信 kernel 的 block 能抢占到空闲 SM

整个流程涉及三层机制的配合。

---

## 第一层：Host 侧的 SM 预算分配

在 `gemm_all2all_transpose.cc:forward_impl` (line 566) 中：

```cpp
gemm_args = GemmAllToAllTransposeArguments{
    ...
    .sm_margin = sm_margin + num_comm_sm   // ← 关键：GEMM 的 SM 扣减量
};
```

假设 H100 有 132 个 SM（实际可用），`sm_margin=0`，`num_comm_sm=8`（8 卡 SP），则：
- GEMM 被告知的可用 SM = `132 - 0 - 8 = 124`
- 通信 kernel 将 launch `8` 个 block

`num_comm_sm` 的默认值在 line 515-517：
```cpp
if (num_comm_sm == -1) {
    num_comm_sm = this->world_size_;  // 默认 = SP group size
}
```
所以默认情况下，通信 kernel 拿到的 block 数 = SP group 中的 rank 数量。

---

## 第二层：GEMM 如何 "让出" SM — CUTLASS Persistent Scheduler

在 `gemm_v3_pre_attn_a2a_transpose_kernel.hpp:252-254`：

```cpp
cutlass::KernelHardwareInfo hw_info{};
hw_info.sm_count =
    cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0) - args.sm_margin;
```

这个 `hw_info` 被传入 CUTLASS `GemmArguments`，最终流向 CUTLASS 的 `GemmUniversalAdapter::run()`：

```
GemmUniversalAdapter::run()
  → dim3 grid = get_grid_shape(params)
    → GemmKernel::get_grid_shape(params)
      → TileScheduler::get_grid_shape(...)
        → PersistentTileSchedulerSm90Params::get_grid_shape(...)   // tile_scheduler_params.h:204
```

在 `tile_scheduler_params.h:214-256`，对于 cluster_size=1 的常见情况：

```cpp
int const sm_count = hw_info.sm_count;  // = total_SM - sm_margin - num_comm_sm

// launch grid 的 "长边" 被 cap 到 sm_count
if (cluster_size == 1) {
    if (raster_order == RasterOrder::AlongN) {
        launch_grid.y = min(sm_count, problem_blocks_total);
    } else {
        launch_grid.x = min(sm_count, problem_blocks_total);
    }
}
```

**关键机制**：CUTLASS persistent scheduler 的 launch grid 大小被设定为 `min(sm_count, total_tiles)`。由于 persistent scheduler 的每个 CTA 在一个 SM 上驻留并循环处理多个 tile，所以 **launch 的 CTA 数 = 占用的 SM 数**。当 `sm_count = 124` 时，GEMM 只启动 124 个 CTA，占用 124 个 SM，留出 8 个 SM。

对于更大的 cluster size（如 2x1），还有 GPC 对齐优化（`get_max_cta_occupancy`，line 56-70），确保 CTA 在 GPC 间均匀分布，但核心逻辑相同：**最终的 CTA 数不会超过 `sm_count`**。

---

## 第三层：通信 kernel 如何 "占用" 让出的 SM

在 `pre_attn_qkv_pack_a2a_impls.cu:326`：

```cpp
int32_t grid_size = params.num_comm_sm;  // = num_comm_sm (比如 8)
pre_attn_qkv_pack_a2a_kernel<<<grid_size, 1024, 0, stream>>>(params);
```

通信 kernel 启动的 block 数恰好等于 `num_comm_sm`。因为每个 block 是持久运行的（循环处理 tile），所以 **每个 block 占用一个 SM**。

与此同时，comm_stream 在构造时被设为最高优先级（`gemm_all2all_transpose.cc:316-317`）：

```cpp
CUDA_CHECK(cudaStreamCreateWithPriority(
    &this->comm_stream_, cudaStreamNonBlocking, get_highest_cuda_stream_priority()));
```

`get_highest_cuda_stream_priority()`（`cuda_common.cc:81-88`）调用 `cudaDeviceGetStreamPriorityRange` 获取设备支持的最高优先级。高优先级 stream 上的 block 在 GPU 调度器中享有优先分配权，确保通信 kernel 的 block 能快速抢占到 GEMM 让出的空闲 SM。

---

## 第四层：时序上的配合保证通信 kernel 不空转

虽然 SM 已经"预留"，但通信 kernel 不应在 GEMM 还没产出任何数据时就开始占用 SM 空转。Host 端通过两道门控确保这一点：

**门控 1：Event 等待** (line 618)
```cpp
CUDA_CHECK(cudaStreamWaitEvent(this->comm_stream_, this->ready_event_));
```
`ready_event_` 在 GEMM launch 之前被 record（line 613），确保通信 kernel 至少在 GEMM 被 dispatch 后才启动。

**门控 2：CUStreamWaitValue — 硬件级内存轮询** (line 619-626)
```cpp
if (get_int_from_env("CUDA_DEVICE_MAX_CONNECTIONS", -1) != 1) {
    CU_CHECK(CUStreamWaitValue(
        this->comm_stream_,
        (CUdeviceptr)(this->barrier_buffer_.data_ptr()),
        1,
        CU_STREAM_WAIT_VALUE_EQ));
}
```

`CUStreamWaitValue` 是 CUDA driver API，它在 **GPU 硬件调度器层面** 插入一个等待：comm_stream 的后续 kernel 不会被 dispatch 到 SM 上，直到 `barrier_buffer_[0] == 1`。而 `barrier_buffer_[0]` 对应 GEMM 的第一个 tile 的 ready flag。

所以时序是：
1. GEMM launch → 第一个 CTA 完成第一个 tile → epilogue 写 `barrier[0] = 1`
2. GPU 调度器检测到 `barrier_buffer_[0] == 1` → 释放 comm_stream 的 kernel dispatch
3. 通信 kernel 的 8 个 block 开始在空闲 SM 上执行，立即能 poll 到已 ready 的 tile

**为什么需要 `CUDA_DEVICE_MAX_CONNECTIONS != 1` 的判断？** 当 `CUDA_DEVICE_MAX_CONNECTIONS=1` 时，所有 stream 共享一个 hardware work queue，GEMM 的 persistent CTA 会完全占满 queue，通信 kernel 无法被 dispatch 进去。此时需要依赖 GEMM 自身 CTA 的自然退出来腾出 slot（这种模式下 overlap 效果较差）。当 `>1` 时，不同优先级的 stream 有各自的 hardware queue，高优先级 comm_stream 的 block 可以独立被调度。

---

## 数值示例

以 H100 (132 SM), 8 卡 SP, `sm_margin=0` 为例：

```
Host 设定:
  num_comm_sm = 8  (default = world_size)
  sm_margin   = 0

GEMM (Producer):
  hw_info.sm_count = 132 - (0 + 8) = 124
  → CUTLASS persistent scheduler launch grid = min(124, total_tiles) 个 CTA
  → 占用 124 个 SM

Communication (Consumer):
  grid_size = 8 个 block
  → 占用 8 个 SM
  → 每个 block 负责一个 remote rank 的 tile 拉取

总计: 124 + 8 = 132 SM (满载)
```

block 内部的工作分配（以 `num_comm_sm >= world_size` 路径为例，`pre_attn_qkv_pack_a2a_impls.cu:282-292`）：

```cpp
int32_t num_block_per_group = params.num_comm_sm / params.world_size;  // = 8/8 = 1
int32_t remote_rank = blockIdx.x / num_block_per_group;  // block i → rank i
// 每个 block 负责从一个 remote rank pull 所有 tile
for (int i = group_id; i < num_tiles_remote_rank; i += num_block_per_group) {
    wait_ready(remote_rank, ...);
    pull_tile_to_local(remote_rank, ...);
}
```

如果 `num_comm_sm = 16`（是 `world_size=8` 的 2 倍），则每个 remote rank 分配 2 个 block，它们以 stride 方式并行处理该 rank 的 tile，加速通信。

---

## 总结：三层协作

```
┌─────────────────────────────────────────────────────────┐
│                    Host 端 (CPU)                         │
│  sm_margin + num_comm_sm → GEMM 的 "让出量"              │
│  num_comm_sm → 通信 kernel 的 grid_size                  │
│  comm_stream 高优先级 → 调度优先权                         │
│  CUStreamWaitValue → 延迟启动直到第一个 tile ready         │
├─────────────────────────────────────────────────────────┤
│               GPU SM 分配 (以 H100 132SM 为例)            │
│                                                         │
│  SM  0-123:  CUTLASS Persistent GEMM (124 CTAs)         │
│              每个 CTA 循环处理多个 tile                    │
│              epilogue 写 barrier flag                    │
│                                                         │
│  SM 124-131: Communication Kernel (8 blocks)            │
│              每个 block 负责 1 个 remote rank             │
│              poll barrier → NVLink P2P pull → transpose  │
│                                                         │
│  两者在时间上重叠: GEMM 产出 tile 的同时，                 │
│  通信 kernel 立即消费已 ready 的 tile                     │
└─────────────────────────────────────────────────────────┘
```

这种"GEMM 主动让出 + 通信 kernel 精确占用 + 高优先级 stream + 硬件级门控"的组合，实现了 **计算与通信的 tile 级流水线重叠**，避免了传统做法中"先算完再通信"的串行开销。
