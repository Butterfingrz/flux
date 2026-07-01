## 一、Ulysses pre-attn qkv-proj + all_to_all 路径，不是“一个 fuse-kernel 里同时把 GEMM 和 all_to_all 都做完”。更准确地说，它是一个`“融合算子/融合运行时”`，是 `"双 kernel + tile 级流水线"`


### ！！！ `注意：这里双流设计中的 Comm Kernel SM 预留的核心目的是：让双流 overlap 更稳定，避免 GEMM 把整张卡占满后通信一直抢不到执行资源`。因此这里需要考虑，`尽可能不损失 GEMM 的吞吐`



关键澄清：这并非在一个 CUDA kernel 内同时做计算和通信。实际架构是： 

`注意这里的 通信 kernel Stream 应该设置为高优先级的 steam`

    gemm_stream (PyTorch stream):    [barrier reset] → [GEMM kernel: 逐 tile 产出 + 写 ready flag]
                                            ↓ event
    comm_stream (高优先级独立 stream):      [wait event] → [Comm kernel: 逐 tile 等 ready → pull + transpose]


`两个 kernel 运行在不同的 CUDA stream 上，占据不同的 SM 集合，在 GPU 上真正并发执行`。GEMM `每完成一个 tile` 就`通过 barrier flag 通知 comm kernel，comm kernel 立即拉取并转置该 tile 数据`，实现 `tile 级流水线`。


  1. 一个 CUTLASS GEMM kernel 负责计算，并在 epilogue 里额外挂一个 tile-ready 发布动作。
  2. 一个独立的通信 kernel 负责从 peer 的对称 buffer 里 pull 数据并做 transpose / QKV unpack。
  3. host 端负责粗粒度编排、stream/event、barrier reset、SM 预留。
  4. device 端负责细粒度同步，也就是“某个 GEMM tile 真正写回后，通信侧才能读它”。



### ！！！ `这里设计为什么没用 TMA ？ 如果在多流用 TMA 做 store，可能 track 每次 tma_store 的时候要 flush global` [可能原因]


### 1.1、为什么不是单一 fuse-kernel

  `关键边界在 GEMM epilogue`。[gemm_v3_pre_attn_a2a_transpose_kernel.hpp] 把正
  常的 `EVT_D 外面包了一层 Sm90AuxSetReady`；[sm90_evt.hpp] 里这个 `visitor 的 visit() 只是透传数值，真正有副作用的是 end()`：`先 tma_store_wait<0>()，确认当前 CTA tile 的 D 已经真的落到 global memory，再 Barrier::arrive_inc(...) 发布 ready flag`。

  所以“融合”的内容不是 all_to_all 数据搬运，而是“producer tile 已经可读”的通知被融合进了 epilogue。这一点在 [code_arch.md] 也写得很明确。


### 1.1.1、SP 切分如何变成 TP 切分

  语义上，这条路径把每个 rank 的输入从 SP 的 [bs, local_seq, hidden]，先做 QKV projection 得到本地 GEMM 输出 [bs, local_seq, nheads_total * head_dim]，再通过自定义all-to-all transpose，变成 attention 需要的“本 rank 持有全 seq、只持有自己 head 子集”的布局。


### ！！！ 注意：这里的 `head_dim 必须整条搬运不是由 producer 侧的 output buffer / barrier 写入逻辑“编码出来”的`, producer 只`保证“某个 GEMM tile 已完整写回并且全局可见`

### ！！！ `必须按整 head 读取、不能切半个 head”这个语义约束，是由 consumer 侧通信 kernel 的 tile 定义、索引分解和 barrier 映射共同实现的` ，`barrier 只是为这些整-head 读取提供时序上的 ready 保证`


### 1.2、完整执行时序

host 端主编排在 [gemm_all2all_transpose.cc], `核心是双 stream 流水`：

这里要注意，`host 并没有做 CPU 侧 busy-wait`。它`只是把 event/wait/barrier kernel 异步排到 GPU stream 上`。
连 sp_group_barrier_all() 本身也是 GPU kernel barrier，不是 CPU barrier：gemm_all2all_transpose.cc:872、cudaipc_barrier_all.cu:45。


  1. 构造函数里先分配对称 gemm_output_buffers_、barrier_buffers_，并创建高优先级 comm_stream_、ready_event_、comm_event_：gemm_all2all_transpose.cc:145、gemm_all2all_transpose.cc:311、Comm_Stream_create.md:1。

  2. forward_impl() 选 GEMM hparams，取出 tile_m/tile_n，这两个值既是 GEMM tile，也是 barrier 网格粒度：gemm_all2all_transpose.cc:527、gemm_v3_pre_attn_a2a_transpose_kernel.hpp:269。

  3. host 先做一次 sp_group_barrier_all()，保证上一轮通信不再读旧 buffer；然后 reset_barrier() 清零 flag，再做一次 sp_group_barrier_all()，保证所有 rank 都看不到上一轮脏 flag：gemm_all2all_transpose.cc:565、gemm_all2all_transpose.cc:600。

  4. GEMM 在当前 stream 上启动；通信侧不是立刻启动，而是 comm_stream_ 先等 ready_event_，再可选地用 CUStreamWaitValue(barrier[0] == 1) 等第一个 tile ready，避免过早空转：gemm_all2all_transpose.cc:610。

  5. 然后 host 在 comm_stream_ 上启动独立通信 kernel：普通模式走 [pre_attn_a2a_transpose_impls.cu]，GQA/QKVPack 模式走 [pre_attn_qkv_pack_a2a_impls.cu]。
  
  6. 最后用 comm_event_ 把通信完成信号回灌到调用 stream，形成 join：gemm_all2all_transpose.cc:655。


### 1.3、文件组成 及 协作实现

#### 两个文件的角色定位

  ┌────────────────┬──────────────────────────────────────────────────────────┬───────────────────────────────────────────────────────────────────┐
  │                │                gemm_all2all_transpose.cc                 │                  pre_attn_a2a_transpose_impls.cu                  │
  ├────────────────┼──────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────┤
  │ 运行域         │ Host 端（CPU 编排，异步排队到 GPU）                      │ Device 端（GPU kernel）                                           │
  ├────────────────┼──────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────┤
  │ 职责           │ 资源管理 + 双 stream 编排 + GEMM 启动 + 通信 kernel 启动 │ 等待 barrier → 跨 rank pull 数据 → 转置写入本地输出               │
  ├────────────────┼──────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────┤
  │ 关注的抽象层次 │ 全局视角：pg_world、rank、stream、event、buffer 分配     │ 单 kernel 视角：线程/block 如何分配 tile、如何等 flag、如何搬数据 │
  ├────────────────┼──────────────────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────┤
  │ 与 GEMM 的关系 │ 调用 cutlass_op->run() 启动 GEMM                         │ 不知道 GEMM 存在，只看 barrier flag                               │
  └────────────────┴──────────────────────────────────────────────────────────┴───────────────────────────────────────────────────────────────────┘


#### 执行时序：二者如何协作

#### ！！！ `内部虽然是双流异步重叠执行，但 host 在末尾会把通信 stream 的完成关系回接到主 stream，确保返回结果时语义是闭合的`

#### ！！！ `复用的 stream 同步事件对象”`。它们本身不做 CPU 同步，`只在每次 forward_impl() 里通过 cudaEventRecord + cudaStreamWaitEvent 建立两条stream 之间的异步依赖`


  文档 code_trasn.md 写得很清楚，这是一个双 kernel + tile 级流水线。用时序图表示：

  Host (gemm_all2all_transpose.cc::forward_impl):
    │
    ├── sp_group_barrier_all(stream)            // 确保上一轮通信结束
    ├── reset_barrier(stream)                   // memset 清零 barrier flag
    ├── sp_group_barrier_all(stream)            // 确保所有 rank 都看到清零
    │
    ├── cudaEventRecord(ready_event_, stream)   // 标记 GEMM 即将启动
    ├── cutlass_op->run(gemm_args, ..., stream) // 主 stream 上启动 GEMM kernel
    │
    ├── cudaStreamWaitEvent(comm_stream_, ready_event_)
    │                                           // comm_stream 等到 GEMM 至少入队
    ├── CUStreamWaitValue(comm_stream_, barrier[0], 1)
    │                                           // GPU 硬件轮询：等第一个 tile ready
    │
    ├── pre_attn_all2all_transpose_impl(...)    // ← 在 comm_stream_ 上启动通信 kernel
    │   即调用 pre_attn_a2a_transpose_impls.cu   //   这就是两个文件的交汇点
    │
    ├── cudaEventRecord(comm_event_, comm_stream_)
    └── cudaStreamWaitEvent(stream, comm_event_) // 主 stream 等通信完成（join）


  交汇点在 gemm_all2all_transpose.cc:374，即：

  pre_attn_all2all_transpose_impl(param, ths_op::from_torch_dtype(this->output_dtype_), stream);

  `host 端组装好 PreAttnAll2AllTransposeParam 结构体（包含所有 rank 的 barrier_ptrs、input_ptrs、tile 粒度信息），然后调用 .cu 文件导出的这个函数`，在 `comm_stream_ 上 launch 通信 kernel`。


#### `参数传递链：host 如何告诉 device "去等什么、读什么`"

  gemm_all2all_transpose.cc 在 a2a_transpose_impl() (line 342-376) 中组装参数：

  PreAttnAll2AllTransposeParam param = {
      .input_ptrs      = gemm_output_ptrs_buffer_,  // 所有 rank 的 GEMM 输出指针（对称 buffer）
      .output_ptr      = output.data_ptr(),          // 本地转置后的输出
      .m_per_barrier   = tile_m,                     // GEMM CTA tile M → barrier 粒度
      .n_per_barrier   = tile_n,                     // GEMM CTA tile N → barrier 粒度
      .barrier_ptrs[i] = barrier_ptrs_[i],           // 所有 rank 的 barrier buffer 指针
      .NUM_COMM_SM     = num_comm_sm,                // 分配给通信的 SM 数量
      // + bs, local_nheads, local_seq_len, head_dim, rank, world_size, TILE_M, TILE_N
  };

  关键：`m_per_barrier 和 n_per_barrier` 就是 `GEMM 的 tile_m 和 tile_n`。这是`连接 producer（GEMM epilogue 中 Sm90AuxSetReady::end() 按 tile 坐标写 flag）和 consumer（通信 kernel 中 wait_ready() 按相同坐标读 flag）的唯一约定`。




## 二、Host 端编排 （gemm_all2all_transpose.cc:forward_impl）


### 2.1、流和事件的创建

 构造函数 (line 311-314):
   cudaStreamCreateWithPriority(&comm_stream_, cudaStreamNonBlocking, highest_priority)
   cudaEventCreate(&comm_event_)
   cudaEventCreate(&ready_event_)

### 2.2、`Host 端同步逻辑详解`

 1. stream 级排序：通过 cudaEventRecord + cudaStreamWaitEvent 确保 comm kernel 不会在 GEMM kernel 入队之前启动

 2. 可选的首 tile 等待：CUStreamWaitValue(barrier_buffer[0], 1) 让 comm_stream 在 GPU 硬件层轮询，直到 GEMM 写出第一个 tile 的 ready flag，再开始执行 comm kernel（当CUDA_DEVICE_MAX_CONNECTIONS != 1 时）

 3. 结束同步：主 stream 等待 comm_event，确保通信完成后才返回输出

 真正的 tile 粒度同步完全在 device 端通过 barrier flag 实现。


### 2.3 `如何处理 GQA 情况下 PackGQA 的 输出 peer memory 的排布`


#### FLUX 的 packQKV 解决方案：`不单独切 Q head 和 KV head，而是把 Q、K、V 打包成一个 "GQA 单元" 来均匀切分` 

##### 可能问题：`如果 GQA 情况下的 kv head 不够打包分给每个 rank , 还是需要进行一定的 kv head repeat, 会存在一些多余的计算开销`

- 一个 GQA 单元 = gqa_ 个 Q head + 1 个 K head + 1 个 V head = (gqa_ + 2) 个 head
- 总 packed head 数 = num_kv_heads * (gqa_ + 2)
- 每 rank 的 packed head 数 = local_nheads = num_kv_heads * (gqa_ + 2) / P

##### `拆分`：

```
 // gemm_all2all_transpose.cc:597-601
 local_q_nheads = local_nheads / (gqa_ + 2) * gqa_;    // Q 份额
 local_k_nheads = local_nheads / (gqa_ + 2);            // K 份额
 local_v_nheads = local_k_nheads;                        // V 份额 = K 份额
```

##### `GEMM 输出 head 轴布局`:

[Q_rank0 | Q_rank1 | ... | Q_rankP-1 | K_rank0 | K_rank1 | ... | K_rankP-1 | V_rank0 | ... | V_rankP-1]
  ←── local_q × P ──────────────────→  ←── local_k × P ──────────────────→  ←── local_v × P ────────→



`把 GEMM 产出的 packed QKV head 轴解释成 Q : K : V = gqa_ :1 : 1 三段`

`真正的 unpack 和 SP->TP all_to_all 是后面的通信 kernel 在写 out_q/out_k/out_v 时一次完成的`
***

关键代码在 `src/gemm_a2a_transpose/ths_op/gemm_all2all_transpose.cc:576` 到 `src/gemm_a2a_transpose/ths_op/gemm_all2all_transpose.cc:601`：

```cpp
local_nheads = n_dim / head_dim / sp_size
local_q_nheads = local_nheads / (gqa + 2) * gqa
local_k_nheads = local_nheads / (gqa + 2)
local_v_nheads = local_k_nheads
```

这里的 `local_nheads` 不是 Q 头数，也不是 K/V 头数，而是“QKV 打包后总 head 数在当前 rank 上的份额”。

如果总 head 满足 GQA 关系：

```text
num_q_heads = gqa_ * num_kv_heads
num_k_heads = num_v_heads = num_kv_heads
```

那么总 packed head 数就是：

```text
num_q_heads + num_k_heads + num_v_heads
= num_kv_heads * (gqa_ + 2)
```

按 `sp_size` 平均到每个 rank 后：

```text
local_nheads = local_kv_heads * (gqa_ + 2)
```

所以：

- `local_nheads / (gqa_ + 2)` 得到的其实就是每个 rank 的 `local_kv_heads`
- `local_q_nheads = local_kv_heads * gqa_`
- `local_k_nheads = local_v_nheads = local_kv_heads`

`FLUX_CHECK(local_nheads % (gqa_ + 2) == 0)` 只是保证这个拆分是整除的。

##### 如何理解这里的 gqa_

这里的 `gqa_` 不是 “query group 的个数”，而是 “每个 KV head 对应多少个 Q head”，也就是：

```text
gqa_ = num_q_heads / num_kv_heads
```

这一点很重要。

比如：

- 如果 `num_q_heads=48`, `num_kv_heads=8`，这里 `gqa_` 应该传 `6`
- 不是传 `8`
- `8` 是 KV group 的个数，不是这段代码需要的比值

这也是为什么代码用的是 `(gqa_ + 2)`，因为它在数的是一个 GQA 单元里的 head 组成：`gqa_` 个 Q，加 1 个 K，加 1 个 V。

##### 实际 unpack 是怎么做的

真正的数据重映射在 kernel 里，不在 host 上。见 `src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:71` 到 `src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:87` 以及 `src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:211` 到 `src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:231`。

它假设 GEMM 输出 head 轴布局是：

```text
[Q_all_ranks | K_all_ranks | V_all_ranks]
```

并且每一段内部按 rank 连续排列。所以 source head index 其实是：

```text
Q: input_nh_idx = out_q_idx + rank * local_q_nheads
K: input_nh_idx = out_k_idx + local_q_nheads * world_size + rank * local_k_nheads
V: input_nh_idx = out_v_idx + (local_q_nheads + local_k_nheads) * world_size
                            + rank * local_v_nheads
```



## 三、EVT 融合链（sm90_evt.hpp）

 CustomEVT = Sm90EVT<Sm90AuxSetReady, EVT_D>

 - EVT_D：正常的 epilogue 计算（alpha * acc 或 beta * C + alpha * acc），将结果 D 写入 global memory
 - Sm90AuxSetReady：包裹在 EVT_D 外面，在 D 写完后执行副作用



### 3.1、`Sm90AuxSetReady::end() 的三步操作`（sm90_evt.hpp:230-241）

```
 CUTLASS_DEVICE void end() {
     auto [m, n, _] = tile_coord_mnl;
     int tile_idx = tile_layout(m, n);     // (1) 把 (m,n) tile 坐标 row-major 展平为 tile_idx
     tma_store_wait<0>();                  // (2) 等待 TMA store 真正完成（数据已落入 global memory）
     Barrier::arrive_inc(                  // (3) 原子写 barrier_ptr[tile_idx] = 1（release 语义）
         params_ptr->barrier_ptr, thread_idx, tile_idx);
 }
 ```

 关键：`tma_store_wait<0>() 确保的不仅是"计算完成`"，而是`"数据已经真正写入 global memory 并对其他 GPU 可见"`。只有在此之后才`发布 ready flag`。



### 3.2、Barrier 的内存语义

 使用 GenericSystemBarrier<NamedBarrierSync> 实现：
 - Producer: fence.acq_rel.sys + red.relaxed.sys.global.add — release fence `确保 D 数据先于 flag 可见`
 - Consumer: ld.global.acquire.sys.b32 — acquire load `确保看到 flag=1 后一定能看到完整的 D 数据`


### 3.3、Barrier 空间布局（gemm_v3_pre_attn_a2a_transpose_kernel.hpp:270-278）

```
nflags = ceil_div(M, tile_m) * ceil_div(N, tile_n)   // 每个 GEMM tile 一个 flag
                                                    // 以 int32 存储，128 字节对齐
```

 `每个 rank 有自己的 barrier buffer，通过 NVSHMEM/IPC 分配，对等 rank 可直接读取`。



## 四、`Consumer 端：通信 Kernel 的等待与拉取`

#### ！！！`注意，需要对 GQA 的 varlen seq 情况进行特殊处理`, 当前在默认情况下，`所有 rank 都按同一个 local_seq 处理`



### 4.1、`两套独立的 Tiling 系统`

 ┌────────┬───────────────────────────────┬───────────────────────────────────────────┐
 │        │        Producer (GEMM)        │              Consumer (Comm)              │
 ├────────┼───────────────────────────────┼───────────────────────────────────────────┤
 │ 粒度   │ tile_m × tile_n（如 128×128） │ TILE_S=256 × TILE_NH=4 × head_dim         │
 ├────────┼───────────────────────────────┼───────────────────────────────────────────┤
 │ 含义   │ CUTLASS 的 CTA tile           │ 通信的逻辑 tile（seq × heads × head_dim） │
 ├────────┼───────────────────────────────┼───────────────────────────────────────────┤
 │ 决定者 │ CUTLASS hparams               │ 通信 kernel 参数                          │
 └────────┴───────────────────────────────┴───────────────────────────────────────────┘


### 4.2、`Comm Kernel 的工作分配`（pre_attn_a2a_transpose_impls.cu:183-198）

```
 __global__ void pre_attn_all2all_transpose_kernel(param) {
     int num_block_per_group = param.NUM_COMM_SM / param.world_size;
     int group_id = blockIdx.x % num_block_per_group;
     int remote_rank = blockIdx.x / num_block_per_group;  // 每组 block 负责一个 remote rank

     for (int i = group_id; i < num_tiles_per_rank; i += num_block_per_group) {
         auto tile_info = get_tile_info(remote_rank, i, param);
         pull_tile_to_local(group_id, num_block_per_group, remote_rank, tile_info, param);
     }
 }
```

 - Grid size = num_comm_sm
 - Block 按 world_size 分组，每组负责从一个 remote rank 拉取数据
 - 每个 block 通过 strided loop 处理多个 tile



### 4.3、`wait_ready() 的三层坐标映射`（pre_attn_a2a_transpose_impls.cu:63-97

以 A2ATranspose 路径为例（`pre_attn_a2a_transpose_impls.cu:63-97`）：

#### 第一层：Consumer tile → Producer M 坐标

```cpp
// tile_info.seq_begin/end 是全局 seq 坐标，需要转换成 remote_rank 上 GEMM 的 M 坐标
producer_m_begin = bs_idx * local_seq_len + seq_begin - remote_rank * local_seq_len;
producer_m_end   = bs_idx * local_seq_len + seq_end   - remote_rank * local_seq_len;

```

Consumer 知道自己要读的是全局 seq 的 `[seq_begin, seq_end)` 段。这段 seq 在 `remote_rank` 的 GEMM 输出中，对应的 M 轴偏移需要减去 `remote_rank * local_seq_len`（因为 `remote_rank` 的 GEMM 只覆盖它自己的 `local_seq` 段）。

#### 第二层：Consumer tile → Producer N 坐标

```cpp
// nh_begin/end 是本 rank 的 local head 索引，需要加上 rank * local_nheads 得到全局 head 索引
// 然后乘以 head_dim 得到 N 轴像素坐标
producer_n_begin = (nh_begin + rank * local_nheads) * head_dim;
producer_n_end   = (nh_end   + rank * local_nheads) * head_dim;

```

Consumer 要拉取的是属于自己 rank 的那些 head，但在 producer 的 GEMM 输出矩阵中，N 轴是 `nheads_total × head_dim`。所以需要把 local head index 转换成全局 N 偏移。

#### 第三层：Producer M/N 坐标 → Barrier 网格索引

```cpp
barrier_m_begin = producer_m_begin / m_per_barrier;      // m_per_barrier = GEMM tile_m
barrier_m_end   = (producer_m_end - 1) / m_per_barrier;
barrier_n_begin = producer_n_begin / n_per_barrier;      // n_per_barrier = GEMM tile_n
barrier_n_end   = (producer_n_end - 1) / n_per_barrier;

```

除以 `m_per_barrier` / `n_per_barrier`（就是 GEMM 的 `tile_m` / `tile_n`）就得到了 barrier 网格中的行列范围。

#### 第四层：等待矩形区域内所有 flag

```cpp
int32_t num_barriers = (barrier_m_end - barrier_m_begin + 1) * (barrier_n_end - barrier_n_begin + 1);
for (int32_t i = threadIdx.x; i < num_barriers; i += blockDim.x) {
    int32_t *flag_ptr = barrier_ptr + (m_idx + barrier_m_begin) * num_barriers_per_row
                      + n_idx + barrier_n_begin;
    while (ld_acquire(flag_ptr) != 1) {}   // system-scope acquire spin
}
__syncthreads();

```

Block 内所有线程并行轮询矩形区域内的 barrier flag，然后 `__syncthreads()` 确保整个 block 都看到所有 flag ready 后才开始拉取数据。


### 4.4、`pull_tile_to_local() 的数据搬运与转置`（pre_attn_a2a_transpose_impls.cu:99-155）

```
 void pull_tile_to_local(group_id, num_block_per_group, remote_rank, tile_info, param) {
     wait_ready(remote_rank, tile_info, param);  // 先等

     // 从 remote_rank 的 gemm_output 中读取
     // 输入布局: [bs, local_seq_len, nheads * head_dim]  (SP 切分)
     // 输出布局: [bs, local_nheads, seq_len, head_dim]   (TP 切分)
     for (int i = tid; i < nelems; i += num_threads) {
         // 解码 → 计算源/目标偏移 → 直接通过 NVLink 读远端 + 写本地
         vec_output_ptr[out_offset] = vec_input_ptr[input_offset];
     }
 }
```

`这是一个 pull 模式：consumer 主动从 peer GPU 的 buffer 中读取数据，而非 producer push。数据在搬运的同时完成布局转置。`



### 4.5 ！！！！ `核心是 Pull 模式实现分布式转置，而不是使用 Push` ！！！！

当前 GPU `算完 GEMM tile 后，并没有"向远端 GPU 写入"`。 整个设计是 pull 模式：

  - GEMM kernel 只写本地：每个 rank 的 GEMM 把结果写入自己的对称 buffer，然后发一个 barrier flag 说"这块 tile 我写好了"
  - 通信 kernel 从远端拉取：每个 rank 的通信 kernel 主动去读其他 rank 的对称 buffer，在搬运的同时完成布局转置


#### ！！！注意这里的设计细节：`因为每个 rank 上的 GEMM 结果需要发给其他 rank`，因此在 ``



#### ！！！ `一定要弄清 Pull 模型（拉取模式）下，谁读谁写` ！！！ `GEMM kernel 不需要感知其他 Rank`
#### ！！！ 通信 kernel 通过`读取本地拿到的其他 Rank 上的 barrier 信息`，`读取远端 buffer 中的 tile 结果`，并`根据 Coord 写入最终分布式转置的对应位置`


```
  Rank 0 的 GEMM：算完 tile → 写入 Rank 0 自己的对称 buffer → 在 Rank 0 自己的 barrier buffer 上置 flag
  Rank 1 的 GEMM：算完 tile → 写入 Rank 1 自己的对称 buffer → 在 Rank 1 自己的 barrier buffer 上置 flag

  Rank 0 的通信 kernel：读 Rank 1 的 barrier flag → 等到 ready → 通过 NVLink 从 Rank 1 的 buffer 拉数据
  Rank 1 的通信 kernel：读 Rank 0 的 barrier flag → 等到 ready → 通过 NVLink 从 Rank 0 的 buffer 拉数据

  不存在"向远端写入"这个动作。 每个 rank 的 GEMM 只碰自己的显存。
```


#### (1)、`对称 buffer 是怎么让"远端可读"的`

  关键在 init_output_buffer() (line 144-188)：

```
  // 通过 IPC/NVSHMEM 分配对称 tensor，所有 local rank 都能访问彼此的显存
  this->gemm_output_buffers_ = flux_create_tensor_list(
      {max_num_comm_buf_, gemm_m, gemm_n}, output_dtype_, pg_world_.get());

  // 本 rank 的 GEMM 只写自己的这一块
  this->gemm_output_buffer_ = this->gemm_output_buffers_[local_rank_];

  // 但收集了 SP group 内所有 rank 的指针
  int32_t sp_group_offset = local_rank_ / sp_size_ * sp_size_;
  for (int32_t i = 0; i < sp_size_; ++i) {
      gemm_output_ptrs_[i] = gemm_output_buffers_[i + sp_group_offset].data_ptr();
  }
```

  `flux_create_tensor_list 底层通过 CUDA IPC 或 NVSHMEM 实现`：`同一节点内的多个 GPU 各自分配一块显存，但通过 NVLink 互连，任何一个 GPU 都可以直接用指针访问其他 GPU的这块显存`。这就是"对称"的含义——`每个 rank 都有一块同样大小的 buffer，并且持有所有 rank 的 buffer 指针`。

  Barrier buffer 同理 (init_barrier_buffer, line 190-203)——`每个 rank 有自己的 barrier buffer，但所有 rank 都持有彼此的 barrier 指针`。




## 五、`分布式转置的实现`

### 5.1、`pull_tile_to_local`

这是整个 SP → TP 布局变换的核心。假设 4 个 rank、每个 rank 有 local_seq=1024、nheads_total=32、local_nheads=8、head_dim=128。

  输入布局（每个 rank 的 GEMM 输出）

```
  gemm_output_buffers_[rank_i] : [bs, local_seq=1024, nheads_total * head_dim = 32*128 = 4096]
                                        ↑ SP 切分：每个 rank 只有全局 seq 的 1/4
                                                           ↑ 包含所有 head 的全部数据
```

```
  输出布局（attention 需要的）

  output : [bs, local_nheads=8, seq_len=4096, head_dim=128]
                 ↑ TP 切分：只有自己的 head 子集     ↑ 但拥有完整 seq

  pull_tile_to_local 的坐标变换逻辑

  以 Rank 1 的通信 kernel 从 Rank 2 拉取数据 为例：

  // Rank 1 要的是 head [8..16)（自己的 local_nheads），seq 范围 [2048..3072)（Rank 2 持有的 local_seq）
  // tile_info = {bs_idx=0, seq_begin=2048, seq_end=3072, nh_begin=0, nh_end=8}
  //    注：seq_begin/end 是全局坐标，nh_begin/end 是 local head 索引

  // 读源地址：在 Rank 2 的 GEMM buffer 中
  input_seq_idx = out_seq_idx % local_seq_len;       // 2048 % 1024 = 0  → Rank 2 buffer 的 seq 维度起始
  input_nh_idx  = out_nh_idx + rank * local_nheads;   // 0 + 1*8 = 8     → 全局 head #8（这是 Rank 1 的第一个 head）
  input_offset  = input_seq_idx * (32*128/VEC) + input_nh_idx * (128/VEC) + hd_idx;
  // → 从 Rank 2 的 buffer[bs=0, seq=0, head=8*128] 位置读

  // 写目标地址：在本地（Rank 1）的 output 中
  out_offset = out_nh_idx * seq_len * vec_head_dim + out_seq_idx * vec_head_dim + hd_idx;
  // → 写到 output[bs=0, nh=0, seq=2048, hd=0] 位置
```

#### 一句话总结这个转置：Rank j 的通信 kernel 去 Rank i 的 buffer 中，只读取属于 Rank j 的那些 head（head [j*local_nheads .. (j+1)*local_nheads)）

跨越 Rank i 持有的全部 local_seq 行；然后把这些数据写入本地 output 的正确全局 seq 位置。对所有 rank 都做一遍后，Rank j 就拼出了"全 seq、只有自己 head"的完整输出。


### 5.2、 通信 kernel 的 block 分配策略

```
  // pre_attn_a2a_transpose_impls.cu:185-197
  int32_t num_block_per_group = param.NUM_COMM_SM / param.world_size;
  int32_t group_id = blockIdx.x % num_block_per_group;
  int32_t remote_rank = blockIdx.x / num_block_per_group;
```


#### Grid size = NUM_COMM_SM（比如分配了 16 个 SM 给通信），按 world_size（比如 4）等分：

  Block 0..3  → 负责从 Rank 0 拉取（group_id=0..3）
  Block 4..7  → 负责从 Rank 1 拉取
  Block 8..11 → 负责从 Rank 2 拉取
  Block 12..15→ 负责从 Rank 3 拉取

每个 group 内的 block 通过 strided loop 处理所有 tile，先 wait_ready 等 barrier，再 pull_tile_to_local 搬运+转置。



### 5.3、tile 级流水线如何实现


  把上面串起来，就得到了 tile 粒度的 producer-consumer 流水线：

  时间 →

  Rank 0 GEMM stream:  [tile(0,0)写入本地buf+置flag] [tile(0,1)] [tile(1,0)] [tile(1,1)] ...
                              ↓ flag ready                ↓           ↓           ↓
  Rank 1 comm stream:     [wait flag] [pull tile(0,0)] [wait] [pull tile(0,1)] ...
                           ↑ 通过NVLink读Rank0的barrier  ↑ 通过NVLink读Rank0的buffer

  - GEMM 不需要等通信，它只管算完一个 tile 就写 flag
  - 通信 kernel 不需要等整个 GEMM 完成，只要对应的 tile flag ready 就立即拉取
  - 两个 kernel 在不同 stream 上、占不同 SM，真正 GPU 并发
  - 实际性能收益：GEMM 计算和跨 GPU 通信在时间上重叠，而非串行

  ---
  总结：数据的完整生命周期

                          GEMM kernel (主stream)                  通信kernel (comm_stream)
                                │                                        │
  Rank i 的 input ──→ GEMM 计算 ──→ TMA store 到                          │
  [bs,local_seq,hidden]         Rank i 的对称buffer                      │
                                [bs,local_seq,nheads*hd]                 │
                                      │                                  │
                                tma_store_wait<0>()                      │
                                fence.acq_rel.sys                        │
                                barrier_flag[tile_idx] = 1               │
                                      │                            ld.acquire 读 Rank i 的 flag
                                      │                            spin 直到 == 1
                                      │                                  │
                                      │                            通过 NVLink 读 Rank i 的 buffer
                                      │                            同时做布局转置
                                      │                            写入 Rank j 的本地 output
                                      │                            [bs,local_nheads,seq,hd]
                                      ▼                                  ▼
                             (继续算下一个tile)              (继续处理下一个tile)

  不存在"向远端写入"。每个 rank 的 GEMM 只写本地，通信 kernel 主动跨 NVLink 拉取。这样设计的好处是：producer（GEMM）完全不需要知道有多少 consumer、consumer
  的布局是什么样的——它只管写数据、发信号。所有的"谁需要我的哪一块数据"的逻辑都在 consumer 侧的坐标映射中。
