# `PreAttnQKVPackA2AParams` 各字段深度解析

这个结构体是 host 端编排层向 device 端通信 kernel 传递的**完整参数包**，编码了通信 kernel 需要知道的一切：从哪里读、往哪里写、按什么粒度同步、如何分配工作。按功能分为六类：

---

## 一、数据指针类（读源 + 写目标）

### `void **input_ptrs` — 所有 rank 的 GEMM 输出 buffer 指针数组

- `input_ptrs[i]` 指向 rank i 的 GEMM 输出对称 buffer，布局为 `[bs, local_seq_len_i, nheads_total * head_dim]`
- 底层通过 `flux_create_tensor_list()` (CUDA IPC/NVSHMEM) 分配，所有 rank 通过 NVLink 互可访问
- 通信 kernel 用 `input_ptrs[remote_rank]` **直接通过 NVLink 读取远端 GPU 数据**——这就是 pull 模式的核心
- 使用位置：`pre_attn_qkv_pack_a2a_impls.cu:192`

### `void *q_ptr` / `void *k_ptr` / `void *v_ptr` — 本地 Q/K/V 输出 buffer

- 三个独立的本地输出 tensor，通信 kernel 将拉取到的数据**按 Q/K/V 类型分拣**写入
- 输出布局分别为 `[bs, seq_len, local_q_nheads, head_dim]`、`[bs, seq_len, local_k_nheads, head_dim]`、`[bs, seq_len, local_v_nheads, head_dim]`
- **这是 QKVPack 路径与普通 A2ATranspose 路径的核心区别**：搬运过程中同时完成 Q/K/V 拆包，省去后续 split
- 分拣逻辑 (`cu:213-224`)：根据 `linear_out_nh_idx` 落在哪个区间，选择写入 q/k/v_ptr

---

## 二、形状描述类

### `int32_t bs` — batch size

- 定义外层 batch 循环总量
- `get_tile_info()` 中从线性 tile 编号反推 `bs_idx = linear_tile_idx / num_tiles_per_bs`
- 所有数据指针都用 `bs_idx * ...` 做 batch 偏移

### `int32_t local_q_nheads` / `local_k_nheads` / `local_v_nheads` — 本 rank 的 Q/K/V head 数

GQA 下三者可以不同（如 Q=32, K=4, V=4）。承担**四重角色**：

1. **定义 local_nheads 总量**：`local_nheads = q + k + v`，决定通信 tile 在 head 维度的范围
2. **驱动 Q/K/V 分拣**：`linear_out_nh_idx < local_q_nheads` → Q，接下来 → K，剩余 → V
3. **驱动 local→global head 索引映射** (`linear_out_nh_idx_to_input_nh_idx`, `cu:71-88`)：
   ```
   GEMM 输出 N 轴排布 = [全部rank的Q heads | 全部rank的K heads | 全部rank的V heads]
   input_nh_idx = out_nh_idx + rank * local_out_nheads + local_nheads_offset * world_size
   ```
   例如要读本 rank 的第 j 个 K head → 跳过整个 Q 段 (`local_q_nheads * world_size`)，再偏移 `rank * local_k_nheads + j`
4. **确定各输出 buffer 的 stride**：`out_seq_stride = local_out_nheads * vec_head_dim`

### `int32_t head_dim` — 每个 head 的维度（如 128）

- **坐标映射**：head 索引 → GEMM N 轴像素坐标（`producer_n = input_nh_idx * head_dim`）
- **向量化基础**：`vec_head_dim = head_dim / VEC_SIZE`，要求 `head_dim % PACK_SIZE == 0`
- **不可分割性**：转置只重排 seq 和 nheads，head 内部元素顺序不变。head_dim 是整条搬运的最内层连续块

---

## 三、分布式拓扑类

### `int32_t rank` — 本 rank 在 SP group 中的编号

- 用于 local→global head 索引偏移：本 rank 的第 j 个 Q head 在 GEMM N 轴上的位置 = `j + rank * local_q_nheads`
- 标识"我是谁"，而非决定"从谁拉"（后者由 `blockIdx.x` 决定）

### `int32_t world_size` — SP group 总 rank 数

- 计算全局 head 总数：`nheads = local_nheads * world_size`
- 计算 barrier 行宽：`num_barriers_per_row = ceil_div(local_nheads * head_dim * world_size, n_per_barrier)`
- global head 索引中的段偏移：`local_nheads_offset * world_size` = 跳过整个 Q 段（或 Q+K 段）的宽度
- block 调度策略的分支条件

### `int32_t cusum_seq_lens[kMaxWorldSize + 1]` — 各 rank 序列长度的**前缀和数组**

支持变长序列场景：`cusum[0]=0`，`cusum[i+1] - cusum[i]` = rank i 的 local_seq_len，`cusum[world_size]` = 全局总 seq_len。

三个用途：
1. 获取 remote rank 的 `local_seq_len`（`cu:95-96`）
2. 获取 remote rank 的 seq 偏移，用于全局 seq 坐标 → GEMM 本地 M 坐标的转换（`cu:101`）
3. 获取全局总 `seq_len` 作为输出 tensor 的 seq 维度（`cu:184`）

---

## 四、Barrier 同步类（producer-consumer 的桥梁）

### `void *barrier_ptrs[kMaxWorldSize]` — 所有 rank 的 barrier flag 数组指针

- `barrier_ptrs[i]` 指向 rank i 的 barrier buffer（每个 GEMM CTA tile 一个 `int32_t` flag）
- GEMM epilogue 的 `Sm90AuxSetReady::end()` 写完 tile 后置 flag=1
- 通信 kernel 用 `ld.global.acquire.sys` 轮询 remote rank 的 flag（`cu:144`），确保看到 flag=1 后一定能看到完整数据

### `int32_t m_per_barrier` / `int32_t n_per_barrier` — barrier 网格粒度 = GEMM 的 tile_m / tile_n

**这是连接两套 tiling 系统的唯一约定**。来自 `hparams.tile_shape()`。

通信 kernel 在 `wait_ready()` 中做三步坐标变换（`cu:125-128`）：
```
consumer tile 的 seq/head 范围
  → producer GEMM 的 M/N 坐标
  → 除以 m_per_barrier / n_per_barrier
  → barrier 网格中的矩形区域
  → 轮询该矩形内所有 flag
```
一个通信 tile 可能跨多个 GEMM tile（如 TILE_S=256 > tile_m=128 → seq 方向跨 2 个），需要等待整个矩形区域 ready。

---

## 五、通信 Tile 控制类

### `int32_t TILE_S` (=256) / `int32_t TILE_NH` (=4) — consumer 侧的 tile 形状

一个通信 tile = `TILE_S 个 seq × TILE_NH 个 heads × 整条 head_dim`。与 GEMM tile 完全独立。

`get_tile_info()` (`cu:236-263`) 将线性 tile 编号解码为 `{bs_idx, seq_begin, seq_end, nh_begin, nh_end}`：
- seq 方向：`major_idx * TILE_S`，末尾 clamp 到 `local_seq_len`
- head 方向：`minor_idx * TILE_NH`，末尾 clamp 到 `local_nheads`

设计权衡：tile 越大 → pipeline 启动延迟越高但 `wait_ready()` 调用越少；`TILE_NH=4` 按 head 数量切分，天然保证不切断 head_dim。

---

## 六、调度控制 + 流控开关

### `int32_t num_comm_sm` — 分配给通信的 SM 数量 = kernel grid size

两种调度模式（`cu:282-312`）：
- `num_comm_sm >= world_size`（常见）：按 `world_size` 等分 block 组，每组专责一个 remote rank，组内 strided loop 处理 tile
- `num_comm_sm < world_size`：每个 block round-robin 处理多个 rank

约束：`num_comm_sm % world_size == 0 || world_size % num_comm_sm == 0`

### `bool skip_barrier` — 是否跳过 barrier 同步

- `false`（默认融合路径）：GEMM 和通信并发，必须 `wait_ready()`
- `true`（no-copy 路径）：GEMM 已全部完成，通信 kernel 只做转置+拆包
- 通过 `BOOL_SWITCH` 转为编译期模板参数 `kSkipBarrier`，零运行时开销

---

## 参数协作流程总结

```
Host 组装:
  hparams.tile_shape() ──→ m/n_per_barrier
  常量 ──→ TILE_S=256, TILE_NH=4
  IPC alloc ──→ input_ptrs, barrier_ptrs
  tensor alloc ──→ q/k/v_ptr

Device 执行:
  num_comm_sm ──→ block 调度 (哪些 block 负责哪个 remote_rank)
       ↓
  TILE_S/TILE_NH + cusum_seq_lens ──→ get_tile_info (线性编号→坐标)
       ↓
  rank + local_q/k/v_nheads ──→ local→global head 映射
       ↓
  m/n_per_barrier + barrier_ptrs ──→ wait_ready (轮询 flag)
       ↓
  input_ptrs[remote_rank] ──→ NVLink 读远端数据
       ↓
  q/k/v_ptr + head_dim ──→ 写入本地输出 (SP→TP 转置 + QKV 拆包)
```
