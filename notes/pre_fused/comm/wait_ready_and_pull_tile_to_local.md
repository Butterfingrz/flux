# `wait_ready` 与 `pull_tile_to_local` 的配合关系分析

## 结论

在 `src/gemm_a2a_transpose/pre_attn_a2a_transpose_impls.cu` 中，`wait_ready` 和 `pull_tile_to_local` 共同构成了一套严格的消费侧协议：

1. `wait_ready` 先判断当前要读取的远端 tile 是否已经完全可读。
2. `pull_tile_to_local` 只有在 `wait_ready` 返回后，才会真正去远端对称通信缓冲区拉取数据，并完成本地转置写回。

因此，这两个函数的关系不是并列关系，而是明确的前后依赖关系：`wait_ready` 是 `pull_tile_to_local` 的前置条件。

对应代码：

- `wait_ready(...)` 定义在 `src/gemm_a2a_transpose/pre_attn_a2a_transpose_impls.cu:64`
- `pull_tile_to_local(...)` 定义在 `src/gemm_a2a_transpose/pre_attn_a2a_transpose_impls.cu:101`
- `pull_tile_to_local(...)` 的第一句就是 `wait_ready(remote_rank, tile_info, param);`

---

## 整体上下文

这条链路的整体目标是把 GEMM 产出的中间结果：

```text
[bs, local_seq_len, nheads * head_dim]
```

重排为 pre-attention 需要的输出：

```text
[bs, local_nheads, seq_len, head_dim]
```

其中：

- `seq_len = local_seq_len * world_size`
- `nheads = local_nheads * world_size`

生产端和消费端的职责划分如下：

- 生产端 GEMM 负责把每个 rank 的局部结果写入对称通信缓冲区。
- 生产端在每个 GEMM tile 写回完成后，设置对应 barrier flag。
- 消费端通信 kernel 再从 `remote_rank` 的缓冲区中把属于自己的那部分数据拉回本地，并完成 transpose。

这也是这里被称为 `pull` 模式的原因：不是生产端主动 push 数据，而是消费端按需去 peer buffer 中读取。

---

## 生产端如何发布 ready

`wait_ready` 能成立，前提是生产端已经为每个 GEMM tile 建立了 ready 标记。

这部分逻辑在：

- `src/gemm_a2a_transpose/gemm_v3_pre_attn_a2a_transpose_kernel.hpp`
- `src/gemm_a2a_transpose/sm90_evt.hpp`

中实现。

核心流程如下：

1. GEMM epilogue 完成一个 tile 的 TMA store。
2. 根据该 tile 的 `(m, n)` 位置计算线性 `tile_idx`。
3. 调用 `Barrier::arrive_inc(...)` 将该 tile 对应的 barrier flag 加到 `1`。

关键代码语义：

```cpp
tma_store_wait<0>();
Barrier::arrive_inc(params_ptr->barrier_ptr, thread_idx, tile_idx);
```

这意味着：

- 只有当该 GEMM tile 的全局内存写回真正完成后，flag 才会被发布。
- 消费端看到 `flag == 1` 时，意味着这块数据已经可以安全读取。

---

## `wait_ready` 的功能

## 功能概括

`wait_ready` 的作用不是简单地“等一个标志位”，而是：

> 将当前消费侧输出 tile 映射回生产侧 GEMM 输出中所覆盖的一个二维 tile 矩形区域，并等待这块区域对应的所有 barrier flag 都变为 ready。

对应代码入口：

```cpp
wait_ready(remote_rank, tile_info, param);
```

### 1. 先把输出 tile 映射回 producer 坐标系

`tile_info` 描述的是消费侧输出 tile：

- `bs_idx`
- `seq_begin`
- `seq_end`
- `nh_begin`
- `nh_end`

但 barrier 是按生产端 GEMM 的 tile 布局建立的，因此 `wait_ready` 先要做一次反向映射：

```cpp
int32_t producer_m_begin = tile_info.bs_idx * param.local_seq_len + tile_info.seq_begin
                           - remote_rank * param.local_seq_len;
int32_t producer_m_end = tile_info.bs_idx * param.local_seq_len + tile_info.seq_end
                         - remote_rank * param.local_seq_len;

int32_t producer_n_begin =
    (tile_info.nh_begin + param.rank * param.local_nheads) * param.head_dim;
int32_t producer_n_end =
    (tile_info.nh_end + param.rank * param.local_nheads) * param.head_dim;
```

这里的含义是：

- `producer_m_*` 对应 GEMM 的 `M` 维，也就是 `bs * local_seq_len` 这条展平维度。
- `producer_n_*` 对应 GEMM 的 `N` 维，也就是完整 hidden 维度上的列区间。
- 当前 rank 只需要全局 head 中属于自己的那一段，所以 `nh` 维会加上 `rank * local_nheads` 的偏移。

### 2. 再把 producer 坐标映射到 barrier tile 网格

barrier 的粒度不是按元素，而是按 GEMM tile。

因此它继续把 producer 的元素区间映射成 barrier tile 的矩形范围：

```cpp
int32_t barrier_m_begin = producer_m_begin / param.m_per_barrier;
int32_t barrier_m_end = (producer_m_end - 1) / param.m_per_barrier;
int32_t barrier_n_begin = producer_n_begin / param.n_per_barrier;
int32_t barrier_n_end = (producer_n_end - 1) / param.n_per_barrier;
```

这里：

- `m_per_barrier` 对应 GEMM 的 `tile_m`
- `n_per_barrier` 对应 GEMM 的 `tile_n`

也就是说，通信 tile 和 GEMM tile 不是同一个切分体系，`wait_ready` 的一个重要职责，就是做这层 tile 粒度转换。

### 3. 等待这个矩形中的所有 barrier 都 ready

接下来，`wait_ready` 遍历这个 barrier 矩形中的所有 flag：

```cpp
while (ld_acquire(flag_ptr) != 1) {
}
```

每个 block 内线程会并行轮询不同的 flag，最后再执行一次：

```cpp
__syncthreads();
```

这一步非常关键，含义是：

- 单个线程只保证自己负责的 flag 已 ready。
- `__syncthreads()` 之后，整个 block 才共同确认“当前 tile 依赖的所有 producer tiles 都 ready 了”。

---

## `pull_tile_to_local` 的功能

## 功能概括

`pull_tile_to_local` 的职责更纯粹：

> 在确认远端数据已经 ready 后，从 `remote_rank` 的通信缓冲区中读取对应 tile，并按照目标输出布局写入本地 `output_ptr`。

对应代码：

```cpp
wait_ready(remote_rank, tile_info, param);
...
vec_output_ptr[out_offset] = vec_input_ptr[input_offset];
```

### 1. 它首先调用 `wait_ready`

函数开头直接调用：

```cpp
wait_ready(remote_rank, tile_info, param);
```

这说明 `pull_tile_to_local` 默认假设：

- 自己不负责判断数据是否 ready
- 只负责在 ready 之后执行数据拉取和重排

### 2. 它从远端对称缓冲区读数据

输入地址来自：

```cpp
ElementVec *vec_input_ptr =
    reinterpret_cast<ElementVec *>(param.input_ptrs[remote_rank]) +
    bs_idx * local_seq_len * vec_hidden_dim;
```

这表示当前 block 正在直接访问 `remote_rank` 的 GEMM 输出缓冲区。

输出地址来自：

```cpp
ElementVec *vec_output_ptr =
    reinterpret_cast<ElementVec *>(param.output_ptr) +
    bs_idx * local_seq_len * vec_hidden_dim;
```

也就是当前 rank 本地输出张量的起始位置。

### 3. 它完成 all-to-all + transpose 的重排

每个线程处理 tile 中的一部分元素，并计算输入输出偏移：

```cpp
const int32_t input_seq_idx = out_seq_idx % local_seq_len;
const int32_t input_nh_idx = out_nh_idx + rank * local_nheads;

const int32_t input_offset =
    input_seq_idx * vec_hidden_dim + input_nh_idx * vec_head_dim + hd_idx;
const int32_t out_offset =
    out_nh_idx * seq_len * vec_head_dim + out_seq_idx * vec_head_dim + hd_idx;
```

这组索引表达了两个核心事实：

- 当前输出的 seq 分片来自 `remote_rank`
- 当前输出的 head 分片属于 `rank`

因此它实现的是：

```text
从 remote_rank 的 [local_seq] 分片中，
抽取当前 rank 负责的 [local_nheads] 分片，
再写成 [bs, local_nheads, seq_len, head_dim] 布局
```

这正是 pre-attention all-to-all transpose 的本质。

---

## 两个函数为什么必须这样配合

核心原因只有一个：

> 一个消费侧 tile 往往依赖多个生产侧 GEMM tiles，而这些 GEMM tiles 的完成时间并不一致。

这里通信 kernel 的 tile 由 `TILE_M` 和 `TILE_N` 决定，而 barrier 粒度由 GEMM 的 `tile_m` 和 `tile_n` 决定。两套 tiling 不同，因此：

- 一个 `pull_tile_to_local` 需要的数据，可能跨越多个 producer barrier tile
- 只等一个 flag 不够
- 必须先把依赖范围精确映射出来，再把这块范围全部等完

所以这两个函数分工非常自然：

- `wait_ready` 负责依赖分析和就绪判定
- `pull_tile_to_local` 负责实际的数据读取和格式重排

如果省略 `wait_ready`，那么 `pull_tile_to_local` 可能在远端 GEMM tile 还没完成 TMA store 时就开始读数据，结果可能是：

- 读到旧值
- 读到部分写回的数据
- 出现跨 rank 的时序错误

---

## 内存可见性保证

这里用的不是普通的 `volatile` 轮询，而是系统域的 acquire/release 语义。

消费者侧读取 flag 时使用：

```cpp
ld.global.acquire.sys.b32
```

生产者侧设置 barrier 时，底层使用的是带 system scope release 语义的实现。

这意味着：

- 生产端在发布 ready 之前，相关数据写回已经完成并被 release
- 消费端在 acquire 到 `flag == 1` 后，能够看到对应数据的最终结果

这正是 `wait_ready` 能作为“可安全读取”的判断条件的根本原因。

---

## 时序关系总结

可以把整个过程概括成下面 5 步：

1. GEMM 在本 rank 的对称输出缓冲区中写入一个 tile。
2. GEMM epilogue 在该 tile 写回完成后，设置对应 barrier flag。
3. 通信 kernel 调用 `wait_ready(remote_rank, tile_info, param)`。
4. `wait_ready` 将当前消费 tile 映射到 producer barrier 矩形，并等待所有相关 flag 为 `1`。
5. `pull_tile_to_local` 开始从 `remote_rank` 缓冲区读取数据，完成 all-to-all + transpose，写入本地输出。

---

## 补充观察

有两个细节值得注意：

### 1. `pull_tile_to_local` 当前不使用 `group_id` 和 `num_block_per_group`

这两个参数虽然被传入：

```cpp
pull_tile_to_local(group_id, num_block_per_group, remote_rank, tile_info, param);
```

但在函数体内部并没有真正参与地址计算或同步逻辑。

这说明当前版本中：

- tile 的调度发生在 kernel 外层循环
- `pull_tile_to_local` 本身只关心单个 tile 的等待与拷贝

### 2. 同样的模式也出现在 `pre_attn_qkv_pack_a2a_impls.cu`

在 `src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu` 中，也保留了完全相同的结构：

- 先 `wait_ready(...)`
- 再 `pull_tile_to_local(...)`

区别只是 QKV pack 版本支持不等长 seq，因此坐标映射从固定 `local_seq_len` 改成了 `cusum_seq_lens`。

这说明这里的设计是稳定的通用模式，而不是仅针对当前文件的特例。

---

## 一句话总结

`wait_ready` 负责把“我要拉的输出 tile”翻译成“生产端哪些 GEMM tiles 必须已经写完”，并等待这些 tile 全部 ready；`pull_tile_to_local` 则在这个条件满足后，才去远端对称缓冲区读取数据并完成 transpose 写回。本质上，它们构成了 pre-attn all-to-all transpose 中标准的“先判定可读，再执行搬运”的消费侧协议。
