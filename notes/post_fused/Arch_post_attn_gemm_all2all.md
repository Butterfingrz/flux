# Ulysses 序列并行中 Attention 前后 `GEMM + All2All` 融合架构分析

## 1. 文档目的

本文整合前两轮分析内容，系统总结当前 `flux` 仓库里 Ulysses 序列并行的两条融合主路径：

- attention 前：`GEMM -> all2all/transpose`
- attention 后：`all2all/transpose -> GEMM`

重点回答下面几个问题：

1. attention 计算前后的 `gemm + all2all`，分别由哪些算子和代码路径实现？
2. 这两条路径在计算和通信融合时，各自的生产者/消费者关系是什么？
3. Host 端到底预计算了什么，device 端又即时计算了什么？
4. barrier、`a2a_signal`、peer buffer、scheduler 在这套设计里分别承担什么职责？
5. attention 前后两条链路在架构上如何对应、如何对照理解？

---

## 2. 总体结论

### 2.1 两条融合链路

当前仓库里 Ulysses 序列并行的融合设计，实际上分成两套方向相反但契约对称的系统：

- attention 前，对应 `src/gemm_a2a_transpose`
  - 语义是：`GEMM -> all2all/transpose`
  - 公开 Python/Torch 算子是 `GemmAllToAllTranspose`

- attention 后，对应 `src/a2a_transpose_gemm`
  - 语义是：`all2all/transpose -> GEMM`
  - 公开 Python/Torch 算子是 `AllToAllTransposeGemm`

### 2.2 融合的核心不是“整批完成后再衔接”

这两条路径的核心都不是：

- “先把整个 all2all 全做完，再统一做 GEMM”
- 或“先把整个 GEMM 全做完，再统一做 all2all”

真正的设计是：

- 生产者按 tile/chunk 粒度发布数据 ready
- 消费者按同一套 tile/chunk 坐标系等待并消费

也就是典型的细粒度 publish/subscribe 式 overlap。

### 2.3 不存在 Host 端显式元素级映射表

结合 `dev_md/ulysses_fused/comm` 下的记录和源码实现，可以明确：

- **不存在一张 Host 端提前展开好的元素级 `src -> dst` 映射表**

Host 端真正固定的是：

- 对称通信缓冲区布局
- peer 基址指针表
- barrier buffer 的槽位规则
- tile/chunk 的粒度规则
- 如果是动态 seq，再加 `cusum_seq_lens`

真正的地址映射，是 device 侧根据这套规则实时按公式求出来的。

---

## 3. 目录与实现分层

### 3.1 attention 后：`src/a2a_transpose_gemm`

这一侧负责 post-attn 的：

- `all2all + transpose + gemm`
- `all2all only + gemm`

关键文件：

- `src/a2a_transpose_gemm/ths_op/all_to_all_transpose_gemm_kernel.cc`
  - 上层 orchestrator
  - 负责把通信和 GEMM 串起来

- `src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.cc`
  - 通信运行时对象
  - 负责分配对称 comm buffer / barrier buffer / sync buffer
  - 负责准备 device pointer table

- `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu`
  - 真正的 post-attn 通信 kernel
  - 包含三条主线：
    - `post_attn_all2all_transpose_kernel`
    - `post_attn_all2all_kernel`
    - `post_attn_all2all_dyn_seq_kernel`

- `src/a2a_transpose_gemm/gemm_v3_post_attn_a2a_transpose_kernel.hpp`
  - 把 `A2ATransposeGemmKernelArguments` 翻译成 CUTLASS/Flux 可执行参数

- `src/a2a_transpose_gemm/sm90_consumer_gemm_tma_warpspecialized_cooperative.hpp`
  - 最底层 SM90 consumer GEMM
  - 真正实现“边等 barrier 边消费 comm buffer 做 GEMM”

### 3.2 attention 前：`src/gemm_a2a_transpose`

这一侧负责 pre-attn 的：

- `gemm + a2a_transpose`
- `gemm + qkv_pack_a2a`

关键文件：

- `src/gemm_a2a_transpose/ths_op/gemm_all2all_transpose.cc`
  - 上层 orchestrator
  - 负责 GEMM、barrier、通信 stream 的编排

- `src/gemm_a2a_transpose/gemm_v3_pre_attn_a2a_transpose_kernel.hpp`
  - 定制 CUTLASS GEMM
  - 把 barrier 发布逻辑接进 epilogue

- `src/gemm_a2a_transpose/sm90_evt.hpp`
  - epilogue 端的 `Sm90AuxSetReady`
  - GEMM tile store 之后对 barrier 做 `arrive_inc`

- `src/gemm_a2a_transpose/pre_attn_a2a_transpose_impls.cu`
  - pre-attn `A2ATranspose` 通信 kernel

- `src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu`
  - pre-attn `QKVPackA2A` 通信 kernel

---

## 4. 两条路径的统一理解框架

### 4.1 post-attn：通信生产，GEMM 消费

attention 后这条路径里：

- 生产者：通信 kernel
- 消费者：GEMM kernel

通信 kernel 会把数据直接写进 GEMM 最终要读的 A 矩阵布局中。

之后 GEMM 不是等待“整个通信完成”，而是在 kernel 内按 `M-chunk` 等 barrier，再边到边算。

### 4.2 pre-attn：GEMM 生产，通信消费

attention 前这条路径里：

- 生产者：GEMM epilogue
- 消费者：后续的 all2all/transpose 或 QKV pack 通信 kernel

GEMM epilogue 每产生一个 tile，就发布一个 barrier flag。

通信 kernel 再根据自己要消费的 tile，反向映射到 producer 的 `M/N` barrier grid 上，等待对应 flag ready。

### 4.3 两者共享的根契约

两条路径虽然方向相反，但都依赖同样的基础契约：

1. 对称、peer-visible 的通信内存
2. 计算侧和通信侧共享同一套全局坐标系
3. barrier 粒度与数据布局规则在两侧保持一致
4. 用 system-scope fence / atomic / release-acquire 来保证跨 GPU 可见性
5. 用专门保留的 `num_comm_sm` 与 `sm_margin` 做通信/计算的 SM 切分

---

## 5. attention 后：`AllToAllTransposeGemm` 详细分析

## 5.1 用户语义与形状

Python 签名定义在 `python/flux/cpp_mod.pyi`。

对于 `AllToAllTransposeGemm`：

- `a2a_only = False` 时：
  - 输入：`[bs, local_num_head, seq, head_dim]`
  - 通信输出：`[bs, local_seq, hidden_dim]`
  - GEMM 输出：`[bs, local_seq, N]`

- `a2a_only = True` 时：
  - 输入：`[bs, seq, local_num_head, head_dim]`
  - 通信输出：`[bs, local_seq, hidden_dim]`
  - GEMM 输出：`[bs, local_seq, N]`

即：

```text
post-attn input
-> PostAttnAllToAllTranspose / PostAttnAllToAllOnly
-> [bs, local_seq, hidden_dim]
-> GEMM
-> [bs, local_seq, N]
```

## 5.2 上层编排器：`AllToAllTransposeGemmOpImpl`

外层实现位于：

- `src/a2a_transpose_gemm/ths_op/all_to_all_transpose_gemm_kernel.cc`

这个类维护：

- 分布式上下文
- `compute_stream`
- `ready_event / compute_event`
- `gemm_op`
- `a2a_op`

其中 `forward_impl()` 是整个 post-attn 融合链路的核心。

主流程可以概括为：

1. 计算 GEMM 的 `M/N/K`
2. 取出本地 `barrier_buffer`
3. 取出本地 `comm_output_buffer`
4. 将 `comm_output_buffer` 直接 reshape 成 `[M, K]` 的 GEMM 输入
5. 在当前流上启动 A2A 通信
6. 在 `compute_stream` 上启动 GEMM
7. 借助 `a2a_signal + barrier_buffer + m_per_barrier` 完成细粒度衔接

这条链路的关键代码语义是：

```text
a2a_op.local_comm_output_buffer()
-> reshape to [M, K]
-> 作为 GEMM 的 A 输入
```

这说明 post-attn 的融合本质，不是通信后再做一次中间重排，而是：

> 通信直接生产 GEMM 最终要读的 A 矩阵。

## 5.3 通信运行时对象：`PostAttnAllToAllTransposeOp`

实现位于：

- `src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.h`
- `src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.cc`

它不是简单 wrapper，而是一个完整的通信运行时对象。

### 5.3.1 Host 端真正准备了什么

`create_symetric_buffers()` 会分配：

1. 对称 comm output buffer
   - 形状是：
   - `[max_num_comm_buf, bs, local_seq, num_heads * head_dim]`

2. barrier buffer
   - 大小按：
   - `bs * ceil_div(local_seq, TILE_M) + 1`
   - 最后一个元素额外作为 `a2a_signal`

3. sync buffer
   - 用于跨 rank 的 block 级同步

4. device 侧 pointer table
   - `output_ptrs[]`
   - `barrier_ptrs[]`
   - `sync_ptrs[]`

也就是说，Host 端准备的是：

- peer 基址指针数组
- barrier 槽位规则
- 通信输出布局
- 动态 seq 时的 `cusum_seq_lens`

而不是显式的元素映射表。

### 5.3.2 `m_per_barrier()`

`PostAttnAllToAllTransposeOp::m_per_barrier()` 直接返回：

```cpp
return this->copy_param_.TILE_M;
```

这非常关键。

因为它意味着：

- 通信侧发布 barrier 的粒度
- GEMM 侧等待 barrier 的粒度

共享同一套 `M` 方向 chunk 规则。

## 5.4 通信 kernel 参数包：`PostAttnAll2AllParams`

ABI 定义位于：

- `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.hpp`

核心字段包括：

- `input_ptr`
- `output_ptrs`
- `barrier_ptrs`
- `sync_barriers`
- `bs / nheads / seq_len / head_dim`
- `rank / world_size`
- `TILE_M`
- `num_comm_sm`
- `a2a_signal`
- `cusum_seq_lens`
- `skip_barrier`

从设计上说，这个参数包就是：

> post-attn 通信阶段的统一 device-side 执行契约。

## 5.5 三条通信主线

真正的通信 kernel 位于：

- `src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu`

共有三条主线：

1. `post_attn_all2all_transpose_kernel`
   - 固定长度
   - 含 transpose

2. `post_attn_all2all_kernel`
   - 固定长度
   - `a2a_only`

3. `post_attn_all2all_dyn_seq_kernel`
   - 动态序列长度
   - `a2a_only`

它们共享同一套执行骨架，只在：

- 输入布局解释
- tile 坐标反解
- barrier 规则
- 是否依赖 `cusum_seq_lens`

这些点上分化。

## 5.6 post-attn 路径为什么没有 Host 显式映射表

### 5.6.1 `get_tile_info()`

固定长度 transpose 路径中：

- `get_tile_info(tile_idx, params)`

会把线性 `tile_idx` 反解为：

- `bs_idx`
- `seq_begin`
- `seq_end`

这个设计说明：

- tile 的全局逻辑坐标不是查表得到的
- 而是由 `seq_len / world_size / TILE_M` 按公式闭式反解

### 5.6.2 `push_tile_to_dst()`

真正的数据映射发生在：

- `push_tile_to_dst()`

其核心语义是：

1. 先根据 `seq_begin / local_seq_len` 确定 `dst_rank`
2. 再根据 `src_seq % local_seq_len` 确定目标 rank 本地的 `dst_seq_idx`
3. 再根据 `rank * local_nheads + src_nh_idx` 确定全局 head 槽位
4. 最后直接写入：

```text
output_ptrs[dst_rank][bs, dst_seq, global_nh, hd]
```

也就是说，post-attn 的 all2all 和 transpose 是同一次 peer store 里一起完成的。

### 5.6.3 为什么能只算一次 `dst_rank`

固定长度 transpose 路径强制：

```text
local_seq_len % TILE_M == 0
```

因此一个通信 tile 不会跨 rank 的 seq shard 边界。

这带来三个直接结果：

1. 整个 tile 内 `dst_rank` 恒定
2. 整个 tile 内 barrier slot 恒定
3. `push_tile_to_dst()` 可以在 tile 级别只算一次目标 rank

这也是 `dev_md/ulysses_fused/comm/note_transpose_tile_bound.md` 里强调的关键约束。

## 5.7 post-attn 的同步设计

这条链路里有两层同步。

### 5.7.1 启动级同步：`a2a_signal`

通信 kernel 一启动，`block0/thread0` 很早就执行：

```text
st.relaxed.gpu.global ... a2a_signal = 1
```

GEMM 提交前通过：

```text
CUStreamWaitValue(stream, a2a_signal, 1, EQ)
```

等待它变成 `1`。

它的语义不是“某个 tile ready”，而只是：

> 通信 kernel 已经发车，GEMM 可以进入等待态了。

### 5.7.2 数据块级同步：`barrier_buffer`

真正保证 correctness 和 overlap 的，是 tile/chunk barrier。

通信 kernel 写完一个 tile 后：

1. `__syncthreads()`
2. `fence.acq_rel.sys`
3. 对远端 `dst_barrier` 做 `atomicAdd_system`
4. 最后一个贡献者用 `st.global.release.sys` 把 slot 写成 `1`

这个顺序保证了：

- 看到 barrier 为 `1` 的消费者，读到的数据一定已经完整写入且系统可见

因此，barrier 的语义不是“有人开始写”，而是：

> 这一块数据已经完整并且可见地发布完毕。

## 5.8 post-attn 的 consumer GEMM

post-attn 的 GEMM 适配位于：

- `src/a2a_transpose_gemm/gemm_v3_post_attn_a2a_transpose_kernel.hpp`

它会把以下额外信息传进 CUTLASS GEMM：

- `barrier_buffer`
- `rank`
- `world_size`
- `m_per_barrier`

随后，底层 SM90 consumer GEMM 实现在：

- `src/a2a_transpose_gemm/sm90_consumer_gemm_tma_warpspecialized_cooperative.hpp`

关键逻辑是：

1. scheduler 给出当前 `work_tile_info.M_idx`
2. GEMM 根据 `M_idx` 计算自己当前 tile 覆盖的 `M` 范围
3. 再把这个 `M` 范围映射成一个或多个 `data_chunk_id`
4. 对应执行：
   - `SystemBarrier::wait_eq(...)`
   - 或 `WarpBarrier::wait_eq(...)`
5. barrier ready 后，才真正去 load A 并做 GEMM

这说明：

- scheduler 的作用主要发生在**消费侧**
- 它不是替通信侧决定目标地址
- 而是让 GEMM 知道“当前这块 tile 需要等哪些 barrier chunk”

## 5.9 post-attn 的设计本质

post-attn 融合真正依赖的契约是：

1. 对称 peer-visible 通信内存
2. 通信输出布局与 GEMM 输入布局完全一致
3. tile 不跨 seq shard
4. 通信侧和计算侧共享同一套 `M-chunk` 规则
5. 发布-订阅式 barrier 协议

一句话总结：

> post-attn 路径不是“all2all 做完再 GEMM”，而是通信 kernel 按共享布局把数据直接写进 GEMM 的 A 矩阵，GEMM 再按 barrier 分块边等边算。

---

## 6. attention 前：`GemmAllToAllTranspose` 详细分析

## 6.1 用户语义与形状

Python 签名定义在 `python/flux/cpp_mod.pyi`。

对于 `GemmAllToAllTranspose`：

- 输入：`[bs, local_seq, hidden_dim]`

有两种通信后处理模式：

1. `A2ATranspose`
   - GEMM 输出：`[bs, local_seq, N]`
   - 通信输出：`[bs, local_num_head, seq, head_dim]`

2. `QKVPackA2A`
   - GEMM 输出：`[bs, local_seq, N]`
   - reshape 后看作：`[bs, local_seq, num_head, head_dim]`
   - 通信输出：
     - `Q: [bs, seq, local_q_nheads, head_dim]`
     - `K: [bs, seq, local_k_nheads, head_dim]`
     - `V: [bs, seq, local_k_nheads, head_dim]`

即：

```text
[bs, local_seq, hidden_dim]
-> GEMM
-> [bs, local_seq, N]
-> A2ATranspose / QKVPackA2A
-> pre-attn output
```

## 6.2 上层编排器：`GemmAllToAllTransposeOpImpl`

实现位于：

- `src/gemm_a2a_transpose/ths_op/gemm_all2all_transpose.cc`

这个类负责：

- 选择 GEMM meta / hparams
- 分配对称 `gemm_output_buffer`
- 分配 barrier buffer
- 创建 `comm_stream`
- 管理 `ready_event / comm_event`
- 调用 pre-attn 通信 kernel

attention 前的主流程可以概括为：

1. GEMM 先在本地对称 `gemm_output_buffer` 里生产输出
2. epilogue 发布 barrier ready
3. `comm_stream` 等待 GEMM 已经开始产出
4. 通信 kernel 按 tile 去等待并消费 `gemm_output_buffer`
5. 通信侧完成 all2all + transpose / qkv pack

## 6.3 Host 侧“更像静态表”的东西是什么

post-attn 不存在显式映射表。

pre-attn 这条路径更接近“Host 端先定一张表”，但这张表本质上不是地址表，而是：

- 由 GEMM tile shape 决定的 barrier tile-grid
- 加上 seq 分段坐标系

### 6.3.1 barrier grid

在：

- `src/gemm_a2a_transpose/gemm_v3_pre_attn_a2a_transpose_kernel.hpp`

里，`get_barrier_workspace_size()` 计算：

```text
nflags = ceil_div(M, tile_m) * ceil_div(N, tile_n)
```

所以 Host 端先根据：

- problem shape 的 `M/N`
- 选中的 `tile_m/tile_n`

定义了一张二维 tile-grid，再把它展平成一维 barrier 数组。

这就是 pre-attn 路径里最像“静态表”的东西。

### 6.3.2 动态序列长度时的 `cusum_seq_lens`

对 `QKVPackA2A` 动态路径，Host 侧还会额外准备：

- `cusum_seq_lens`

它定义了每个 rank 在全局 seq 坐标系上的分段起止位置。

所以 pre-attn 的“Host 端静态规则”更准确地说是：

- barrier tile-grid
- seq 分段坐标系

## 6.4 pre-attn 的 GEMM：epilogue 负责发布 ready

pre-attn 的 GEMM 适配位于：

- `src/gemm_a2a_transpose/gemm_v3_pre_attn_a2a_transpose_kernel.hpp`

它在 CUTLASS epilogue 里接入了：

- `Sm90AuxSetReady`

具体实现位于：

- `src/gemm_a2a_transpose/sm90_evt.hpp`

关键逻辑：

1. epilogue 构造 tile-layout：

```text
tile_layout = make_layout(make_shape(m_tiles, n_tiles), make_stride(n_tiles, 1))
```

2. 在 epilogue `end()` 中：

```text
tile_idx = tile_layout(m, n)
Barrier::arrive_inc(params_ptr->barrier_ptr, thread_idx, tile_idx)
```

也就是说：

- 每个 GEMM tile store 完成后
- 对应一个 barrier flag 被发布为 ready

因此 pre-attn 的 producer 不是通信 kernel，而是：

> GEMM epilogue。

## 6.5 pre-attn 的通信 kernel：等待 producer tile-grid

attention 前的通信 kernel 分成两类。

### 6.5.1 `A2ATranspose`

实现位于：

- `src/gemm_a2a_transpose/pre_attn_a2a_transpose_impls.cu`

这里的关键函数是：

- `wait_ready()`
- `pull_tile_to_local()`
- `get_tile_info()`

其核心逻辑是：

1. 当前通信 tile 先映射出它对应的 producer 数据矩形：
   - `producer_m_begin/end`
   - `producer_n_begin/end`

2. 再把这个矩形投影到 barrier grid：
   - `barrier_m_begin/end`
   - `barrier_n_begin/end`

3. 最后等待这块矩形覆盖的所有 barrier 都等于 `1`

之后再真正把 peer `gemm_output_buffer` 中的数据 pull 到本地输出 tensor 中。

### 6.5.2 `QKVPackA2A`

实现位于：

- `src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu`

相比 `A2ATranspose`，它多了：

- Q/K/V 头索引映射
- `cusum_seq_lens`
- `local_q_nheads / local_k_nheads / local_v_nheads`

但本质相同：

1. 先把自己要消费的 tile 映射成 producer 的 `M/N` 范围
2. 再映射成 barrier grid 上的一块矩形
3. 等这块矩形的所有 ready flag 置位
4. 再从 peer buffer 拉数据并拆成 Q/K/V

## 6.6 pre-attn 的同步链路

attention 前的同步链路大体是：

1. Host 先 reset barrier = 0
2. GEMM epilogue 在 tile store 结束后 `arrive_inc`
3. `comm_stream` 等 `ready_event`
4. 通信 kernel 再按 tile 粒度等待 barrier ready

这里和 post-attn 最大的区别在于：

- pre-attn 没有 `a2a_signal + consumer GEMM`
- 而是 `producer GEMM epilogue + consumer comm kernel`

也就是说：

- post-attn 是“通信发车 -> GEMM 内部等 tile”
- pre-attn 是“GEMM 产出 tile -> 通信再去消费 tile”

## 6.7 pre-attn 的设计本质

一句话总结：

> pre-attn 路径的核心不是 Host 预先把元素地址全算好，而是 Host 预先定义 producer 侧的 barrier tile-grid，device 再把通信 tile 区域映射到这张静态 grid 上并等待 ready。

---

## 7. 对照总结：attention 前 vs attention 后

| 维度 | attention 前 | attention 后 |
| --- | --- | --- |
| 算子目录 | `src/gemm_a2a_transpose` | `src/a2a_transpose_gemm` |
| 公开算子 | `GemmAllToAllTranspose` | `AllToAllTransposeGemm` |
| 宏观方向 | `GEMM -> A2A` | `A2A -> GEMM` |
| 生产者 | GEMM epilogue | 通信 kernel |
| 消费者 | 通信 kernel | consumer GEMM |
| barrier 语义 | GEMM tile ready | A 矩阵 chunk ready |
| barrier 形状 | 2D `M x N` tile-grid | 1D `M-chunk` slot |
| Host 静态规则 | barrier tile-grid + `cusum_seq_lens` | peer 指针表 + barrier slot 规则 + `TILE_M` |
| 地址映射主逻辑 | device 把通信 tile 映射回 producer 矩形 | device 用 `get_tile_info + push_tile_to_dst` 直接算 peer 目标地址 |
| overlap 关键点 | GEMM epilogue 发布 tile ready，通信按矩形等待 | GEMM kernel 内部按 chunk 等 barrier 后消费 |
| scheduler 主要作用 | 主要用于 GEMM 自身 tile 执行 | 主要用于消费侧确定当前 tile 该等哪些 chunk |

---

## 8. attention 前 / attention 后对照时序图

下面这张图把两条融合链路并排展开。时间方向都是自上而下。

```mermaid
flowchart LR
  subgraph PRE["Attention 前: GEMM -> All2All / Transpose"]
    direction TB
    PRE0["1. Host 编排
- 选择 GEMM hparams / tile_m / tile_n
- 分配对称 gemm_output_buffer
- 分配 barrier grid"]
    PRE1["2. 复位同步
- reset barrier = 0
- sp_group_barrier_all()"]
    PRE2["3. 启动 GEMM
- 输入: [bs, local_seq, hidden_dim]
- 输出先写入 local symmetric gemm_output_buffer"]
    PRE3["4. GEMM epilogue 发布 ready
- 每个 GEMM tile store 完成后
- arrive_inc(tile_idx) -> barrier grid"]
    PRE4["5. comm_stream 衔接
- wait ready_event
- 可选: wait barrier[0] == 1"]
    PRE5["6. 通信 kernel 等待并消费
- wait_ready()
- 把通信 tile 映射回 producer 的 M/N 矩形"]
    PRE6["7. pull / 重排
- 从 peer gemm_output_buffer 拉取
- A2ATranspose 或 QKVPackA2A"]
    PRE7["8. 输出
- A2ATranspose: [bs, local_nh, seq, hd]
- QKVPackA2A: [Q, K, V]"]
    PRE0 --> PRE1 --> PRE2 --> PRE3 --> PRE4 --> PRE5 --> PRE6 --> PRE7
  end

  subgraph POST["Attention 后: All2All / Transpose -> GEMM"]
    direction TB
    POST0["1. Host 编排
- 分配对称 comm_output_buffer
- 分配 barrier slots
- 准备 output_ptrs / barrier_ptrs / sync_ptrs"]
    POST1["2. stream 衔接
- ready_event 传给 compute_stream"]
    POST2["3. 启动通信 kernel
- 输入: [bs, local_nh, seq, hd]
  或 [bs, seq, local_nh, hd]"]
    POST3["4. 通信 kernel 生产数据
- st a2a_signal = 1
- get_tile_info()
- push_tile_to_dst()"]
    POST4["5. peer store 直写最终布局
- 直接写 output_ptrs[dst_rank]
- 布局就是 [bs, local_seq, nheads, hd]"]
    POST5["6. 发布 chunk ready
- fence.acq_rel.sys
- atomicAdd_system
- release store -> barrier chunk"]
    POST6["7. consumer GEMM 启动
- CUStreamWaitValue(a2a_signal)
- scheduler 用 M_idx 反解所需 chunk"]
    POST7["8. 边等边算
- wait barrier(chunk) == 1
- 直接把同一块 comm buffer 当作 [M, K] 读入 GEMM"]
    POST8["9. 输出
- [bs, local_seq, N]"]
    POST0 --> POST1 --> POST2 --> POST3 --> POST4 --> POST5 --> POST6 --> POST7 --> POST8
  end
```

### 8.1 读图时最值得抓住的 4 个点

1. `pre-attn` 是 `GEMM 生产 -> 通信消费`
   - barrier 表示“GEMM tile ready”

2. `post-attn` 是 `通信生产 -> GEMM 消费`
   - barrier 表示“A 矩阵某个 M-chunk ready”

3. `pre-attn` 更接近 pull 模式
   - 通信 kernel 去 peer `gemm_output_buffer` 拉数据

4. `post-attn` 更接近 push 模式
   - 通信 kernel 直接把数据推到 peer 的最终 GEMM 输入布局中

---

## 9. 用更工程化的话概括这套架构

如果只用一句工程化的话概括：

> Flux 在 Ulysses 序列并行里，并没有把“融合”做成一个单一 mega-kernel，而是把它拆成“通信运行时对象 + 自定义通信 kernel + CUTLASS 定制 GEMM”的协作系统，并通过共享的内存布局协议与 barrier 协议，把通信和计算在 tile/chunk 粒度上接起来。

再拆开来说：

- post-attn 的关键创新是：
  - 让 all2all 直接写入 GEMM 的最终 A 矩阵布局
  - 再让 consumer GEMM 依据 `M` 方向 chunk barrier 做 just-in-time 消费

- pre-attn 的关键创新是：
  - 让 GEMM epilogue 在 tile store 后直接发布 ready
  - 再让后续通信 kernel 把自己的消费 tile 映射回 producer 的 barrier tile-grid 上

所以 attention 前后两条路径，看似方向不同，但实际上是一对镜像设计：

- 一边是 `comm produces, gemm consumes`
- 一边是 `gemm produces, comm consumes`

它们统一服从的，是同一类架构思想：

- 对称显存
- peer 可访问
- 共享全局坐标系
- 共享 barrier 编号规则
- 细粒度 tile/chunk 级发布与消费

---

## 10. 最终总结

### 10.1 attention 后路径的本质

attention 后的 `AllToAllTransposeGemm`，本质是：

- 通信 kernel 把 post-attn 数据直接写进 GEMM 最终要读的 A 矩阵
- `a2a_signal` 只负责 kernel 启动级衔接
- 真正的 overlap 靠 `barrier_buffer + m_per_barrier + consumer GEMM`

所以它是：

> `all2all/transpose` 生产 GEMM 输入，GEMM 按 chunk 边等边算。

### 10.2 attention 前路径的本质

attention 前的 `GemmAllToAllTranspose`，本质是：

- GEMM epilogue 先按 tile 发布 ready
- 通信 kernel 再按自己的消费 tile 去等待 producer barrier grid
- 然后完成 `a2a_transpose` 或 `qkv_pack_a2a`

所以它是：

> GEMM 先生产中间结果，通信再按 barrier tile-grid 逐块消费。

### 10.3 最重要的抽象结论

从体系结构上看，Ulysses fused 方案成立的根本，不是：

- Host 端提前做了一张元素级映射表
- 或 scheduler 替通信决定了目标地址

真正的原因是：

1. 通信和计算对同一块全局逻辑矩阵使用了同一套坐标语义
2. Host 只需把 buffer、pointer table、barrier 规则这些“静态契约”准备好
3. device 在运行时按公式实时解出 tile 的全局坐标
4. 生产者与消费者通过细粒度 barrier 在 tile/chunk 粒度上衔接

因此，这套设计最准确的描述是：

> 不是“先通信再计算”或“先计算再通信”的串行拼接，而是基于共享布局协议和 barrier 协议的 tile 级计算通信流水化融合。
