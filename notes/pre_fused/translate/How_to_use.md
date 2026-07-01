# How to use `GemmAllToAllTranspose`

## 1. 结论先说清楚

`src/gemm_a2a_transpose/ths_op/gemm_all2all_transpose.cc` 里的这套实现，不是把 Ulysses pre-attention 的 `GEMM + all-to-all` 做成一个“单一 fuse kernel”。

更准确地说，它是一个：

- 双 kernel
- 双 CUDA stream
- host 端编排
- tile 级 ready/consume 流水

的“融合运行时”。

对 Python 暴露时，它也不是 `torch.ops.xxx` 风格的函数式接口，而是被封装成一个 Python 类：

```python
flux.GemmAllToAllTranspose(...)
```

训练框架侧的接入方式，本质上就是：

1. 初始化分布式和 Flux 的对称显存/peer memory 环境。
2. 在 Python 中构造一个 `flux.GemmAllToAllTranspose` 对象。
3. 在 attention/qkv projection 所在模块的 `forward()` 中调用它的 `forward()` 或 `pre_attn_*()` 方法。

仓库里目前**没有**现成的 Megatron/DeepSpeed/TransformerEngine 适配层，也**没有**这个 op 的上层 `torch.autograd.Function` 包装。实际可见的上层用法，主要在：

- `test/python/gemm_a2a_transpose/test_gemm_a2a_transpose.py`
- `test/python/gemm_a2a_transpose/test_pre_attn_a2a.py`
- `tools/tune_gemm_a2a_transpose_kernel.py`

所以“接入训练框架”的真实含义是：外部框架自己包一层 module/function，把这个类对象当成 forward 内核来调。

---

## 2. 这条链路在仓库里的封装关系

从 C++ 到 Python，再到训练侧使用，完整调用链是：

```text
CUDA kernels
  ├─ pre_attn_a2a_transpose_impls.cu
  └─ pre_attn_qkv_pack_a2a_impls.cu
         ▲
         │
Host-side op implementation
  └─ src/gemm_a2a_transpose/ths_op/gemm_all2all_transpose.cc
         ▲
         │
pybind registration
  └─ src/pybind/gemm_a2a_transpose.cc
         ▲
         │
pybind module initialization
  └─ src/pybind/ths_op.cc
         ▲
         │
Python loader / re-export
  ├─ python/flux/cpp_mod.py
  └─ python/flux/__init__.py
         ▲
         │
training / test side
  ├─ test/python/gemm_a2a_transpose/test_gemm_a2a_transpose.py
  └─ test/python/gemm_a2a_transpose/test_pre_attn_a2a.py
```

构建链路是：

- `src/gemm_a2a_transpose/CMakeLists.txt` 把 `pre_attn_a2a_transpose_impls.cu`、`pre_attn_qkv_pack_a2a_impls.cu`、自动生成的 kernel 注册代码和 tuning config 一起编进 `flux_cuda_gemm_a2a_transpose`。
- `src/ths_op/CMakeLists.txt` 再把所有 `ths_op/*.cc` 链接成 `libflux_cuda_ths_op.so`。
- Python 侧 `python/flux/cpp_mod.py` 通过 `ctypes.CDLL` 预加载 `libflux_cuda.so` 和 `libflux_cuda_ths_op.so`，然后 import `flux_ths_pybind`。

对应文件：

- `src/gemm_a2a_transpose/CMakeLists.txt`
- `src/ths_op/CMakeLists.txt`
- `python/flux/cpp_mod.py`

---

## 3. C++ 入口类到底封装了什么

入口类定义在：

- `src/gemm_a2a_transpose/ths_op/gemm_all2all_transpose.h`
- `src/gemm_a2a_transpose/ths_op/gemm_all2all_transpose.cc`

它对外暴露的是一个类 `GemmAllToAllTransposeOp`，内部是 PIMPL：

```cpp
class GemmAllToAllTransposeOp {
 public:
  std::vector<torch::Tensor> forward(...);
  std::vector<torch::Tensor> pre_attn_qkv_pack_a2a(...);
  torch::Tensor pre_attn_a2a(...);
  std::vector<torch::Tensor> pre_attn_qkv_pack_a2a_no_cpy(...);
  torch::Tensor pre_attn_a2a_no_cpy(...);
  torch::Tensor get_input_comm_buf(...);
  void sp_group_barrier_all();
  std::vector<torch::Tensor> profiling(...);
};
```

### 3.1 构造函数里做了哪些资源初始化

`GemmAllToAllTransposeOpImpl` 构造函数里，做了四件最关键的事：

1. 解析分布式拓扑信息
2. 分配对称 GEMM 输出 buffer
3. 分配 barrier buffer 和 SP group sync buffer
4. 创建高优先级 `comm_stream_` 和两个 event

### 3.1.1 分布式拓扑是怎么编码的

构造函数并不是直接接收一个 `sp_group`。

它接收的是：

- `pg_world`
- `nnodes`
- `sp_size`

然后自己算出：

- `world_size_`
- `local_world_size_ = world_size_ / nnodes`
- `local_rank_`
- `sp_rank_ = local_rank_ % sp_size`
- `sp_group_offset = local_rank_ / sp_size * sp_size`

这意味着：

- Python/训练侧传给它的是**全局 TP/World group**
- 具体的 SP subgroup 是在 C++ 内部通过 `sp_size` 从 local ranks 切出来的

这也是为什么在测试里：

- Torch reference 路径会显式创建 `sp_group`
- 但 Flux op 构造时传进去的仍然是 `TP_GROUP`

也就是说，`sp_group` 对 Flux op 本体不是输入参数，它只是测试侧为了做 `torch.distributed.all_to_all_single` 参考实现而创建的 group。

### 3.1.2 对称 GEMM 输出 buffer

`init_output_buffer()` 会调用：

```cpp
flux_create_tensor_list({max_num_comm_buf_, gemm_m, gemm_n}, output_dtype_, pg_world_.get());
```

得到的是一组“对称分布”的 tensor。语义上可以理解为：

- 每个 rank 都分配一份自己的显存 buffer
- 然后通过 CUDA IPC 或 NVSHMEM，把这些显存地址变成 peer-visible
- 最终本 rank 可以直接持有同一个 SP group 内其它 rank 的 buffer 指针

随后代码会把：

- `gemm_output_ptrs_[i]`
- `comm_buf_ptrs_buffer_list_[i]`

这两类 host 上的 pointer table，再复制成 device tensor，供通信 kernel 直接读取。

这就是后面通信 kernel 可以“直接对 peer memory 做 load”的基础。

### 3.1.3 barrier buffer 和 sync buffer

这里还有两种同步缓冲区：

- `barrier_buffers_`
- `sp_group_sync_buffers_`

作用不同：

- `barrier_buffers_` 是**tile-ready flag 空间**
- `sp_group_sync_buffers_` 是**粗粒度 group barrier**

前者给“tile 级生产-消费同步”用，后者给“这一轮 reset 完了/上一轮通信结束了”这种粗同步用。

### 3.1.4 comm stream / events

构造函数还会创建：

- `comm_stream_`
- `ready_event_`
- `comm_event_`

其中 `comm_stream_` 是高优先级、non-blocking stream。

这就形成了后面的双流结构：

- 当前 PyTorch stream：跑 GEMM
- `comm_stream_`：跑 A2A transpose / QKV unpack 通信 kernel

---

## 4. `forward_impl()` 才是核心 host 编排逻辑

完整 GEMM + 通信 流程的主入口不是 `forward()` 本身，而是内部的：

```cpp
forward_impl(...)
```

`forward()` 只是拿当前 CUDA stream，然后把参数转发给 `forward_impl()`。

### 4.1 输入与运行时参数检查

这里先做的事情包括：

- 校验输入维度
- 校验 BF16 类型
- 校验 shape 上限
- 根据 `seq_lens_cpu` 计算 `cusum_seq_lens_`

`seq_lens_cpu` 只允许在 `QKVPackA2A` 下使用，而且要求：

- 在 CPU 上
- `dtype == int32`
- 长度等于 `sp_size`

它的作用是支持不同 rank 的 `local_seq_len` 不相等，也就是这里对“DP 场景下不等长 sequence”做了特殊处理。

### 4.2 选择 CUTLASS GEMM kernel

`forward_impl()` 会先构造：

- `meta`
- `rt_config`

然后通过：

```cpp
OpRegistry::instance().get_hparams(meta, rt_config);
OpRegistry::instance().get_op(meta, hparams);
```

拿到具体的 CUTLASS GEMM 实现，并从 `hparams.tile_shape()` 提取出：

- `tile_m`
- `tile_n`

这两个值非常关键，因为它们不仅决定 GEMM tile，也会被原样传给后面的通信 kernel，作为 barrier 网格粒度。

### 4.3 host 端组装 GEMM 参数

host 会把运行时参数打成一个：

```cpp
GemmAllToAllTransposeArguments
```

核心字段包括：

- `input`
- `weight`
- `bias`
- `gemm_output`
- `barrier_ptrs`
- `sm_margin`

这里的关键是：

- `gemm_output = gemm_output_buffer_.data_ptr()`
- `barrier_ptrs = barrier_ptrs_.data()`
- `sm_margin = sm_margin + num_comm_sm`

含义分别是：

- GEMM 输出先写进对称 buffer，不直接写最终 attention 布局
- GEMM kernel 会把 tile-ready flag 发到本 rank 的 barrier buffer
- GEMM 让出 `num_comm_sm` 个 SM 给通信侧，避免把整张卡吃满

### 4.4 Barrier reset 与两次 group barrier

在真正 launch GEMM 之前，host 会做：

1. `sp_group_barrier_all(stream)`
2. `reset_barrier(stream)`
3. `sp_group_barrier_all(stream)`

这两个 group barrier 的语义不同：

- 第一次：确保上一轮通信 kernel 不再读旧 buffer
- 第二次：确保所有 rank 都看到了 barrier 清零，不会误读上轮脏 flag

这里非常重要的一点是：

**host 没有做 CPU busy-wait。**

它只是把这些同步动作异步排到 CUDA stream 上。`sp_group_barrier_all()` 本身也不是 CPU barrier，而是一个 GPU-side barrier kernel。

### 4.5 双 stream 调度顺序

最关键的几行是：

```cpp
cudaEventRecord(ready_event_, stream);
cutlass_op->run(..., stream);

cudaStreamWaitEvent(comm_stream_, ready_event_);
CUStreamWaitValue(comm_stream_, barrier_buffer_[0], 1, CU_STREAM_WAIT_VALUE_EQ);
```

这里要特别强调一个很容易看错的点：

`ready_event_` 是在 GEMM launch 之前记录的，所以它**不是**“GEMM 完成事件”。

它的真实作用是：

- 让 `comm_stream_` 不会越过前面的 barrier reset / workspace init
- 保证通信侧是在 GEMM 已经入队之后再开始排队

真正决定“某个 tile 能不能读”的，不是这个 event，而是 barrier flag。

`CUStreamWaitValue(barrier[0] == 1)` 的作用，从代码意图上看，是为了避免高优先级 `comm_stream_` 过早把通信 kernel 发出去并空转/抢占 SM。换句话说：

- event 负责“粗粒度 launch 次序”
- barrier flag 负责“细粒度 tile-ready 次序”

### 4.6 通信 kernel 的启动

然后 host 根据 `comm_op_` 分两条路径：

#### 路径 A：`A2ATranspose`

调用：

```cpp
a2a_transpose_impl(...)
```

它会组装 `PreAttnAll2AllTransposeParam`，然后 launch：

```cpp
pre_attn_all2all_transpose_impl(...)
```

最终输出布局是：

```text
[bs, local_nheads, seq_len, head_dim]
```

#### 路径 B：`QKVPackA2A`

调用：

```cpp
qkv_pack_a2a_impl(...)
```

它会组装 `PreAttnQKVPackA2AParams`，然后 launch：

```cpp
pre_attn_qkv_pack_a2a_impl(...)
```

最终输出为三个 tensor：

- `out_q`
- `out_k`
- `out_v`

布局分别是：

```text
[bs, seq_len, local_q_nheads, head_dim]
[bs, seq_len, local_k_nheads, head_dim]
[bs, seq_len, local_v_nheads, head_dim]
```

对于 GQA，`local_q_nheads/local_k_nheads/local_v_nheads` 会根据 `gqa` 从 `local_nheads` 中拆出来。

### 4.7 最后回灌到主 stream

通信 kernel launch 完之后，host 会：

```cpp
cudaEventRecord(comm_event_, comm_stream_);
cudaStreamWaitEvent(stream, comm_event_);
```

也就是说：

- 内部虽然是双流 overlap
- 但返回给调用者前，语义上仍然是闭合的

调用者拿到的输出，已经在当前调用 stream 上被正确 join 过了。

---

## 5. “双 kernel + tile 级流水线”到底是怎么成立的

这部分是整个实现最核心的设计。

### 5.1 GEMM 侧不是普通 epilogue，而是带 tile-ready publish

`src/gemm_a2a_transpose/gemm_v3_pre_attn_a2a_transpose_kernel.hpp` 里，SM90 epilogue 被改造成：

```text
正常 EVT_D
  外面再包一层 Sm90AuxSetReady
```

也就是：

- 先正常把 GEMM tile 的 D 写回 global memory
- 再在 epilogue 结束时发布“这个 tile ready 了”的 barrier flag

对应实现位置：

- `gemm_v3_pre_attn_a2a_transpose_kernel.hpp`
- `sm90_evt.hpp`

### 5.2 `Sm90AuxSetReady` 做了什么

`Sm90AuxSetReady::end()` 的逻辑非常明确：

1. 根据当前 CTA 的 `(m, n)` tile 坐标，映射成 barrier 的 tile index
2. `tma_store_wait<0>()`，等当前 tile 真正写回 global memory
3. `Barrier::arrive_inc(...)`，把对应 flag 置成 ready

这就保证了：

- 通信 kernel 看到 flag == 1 时
- 对应 GEMM tile 的输出确实已经全局可见

### 5.3 通信 kernel 如何消费这些 ready flag

通信 kernel 不是盲拉数据，而是先做 tile 坐标变换：

- consumer output tile
- 映射回 producer GEMM 的 `(M, N)` 坐标区间
- 再映射回 barrier 网格上的一个矩形区域

然后它会轮询这个矩形里所有 flag：

```cpp
while (ld_acquire(flag_ptr) != 1) {}
```

等全部 ready 后，才真正从 peer 的对称 buffer 拉数据。

所以这条流水线的关键约定是：

- GEMM 用 `tile_m/tile_n` 作为 producer tile 粒度
- 通信侧把自己的 tile 映射回同一套 barrier 网格
- barrier 是“producer tile 是否已经可读”的唯一时序契约

---

## 6. Python 接口是怎么暴露出来的

### 6.1 pybind 注册

`src/pybind/gemm_a2a_transpose.cc` 中，做了这样一层注册：

```cpp
py::class_<GemmAllToAllTransposeOpCls>(m, "GemmAllToAllTranspose")
```

其中：

```cpp
using GemmAllToAllTransposeOpCls = TorchClassWrapper<GemmAllToAllTransposeOp>;
```

而 `TorchClassWrapper<T>` 定义在：

- `include/flux/ths_op/ths_pybind.h`

它本质是：

```cpp
struct TorchClassWrapper : public torch::CustomClassHolder, T
```

也就是说：

- 它不是简单的裸 C++ 类
- 但最终暴露给 Python 的形态，仍然是一个 pybind class

### 6.2 pybind 模块初始化

`src/pybind/ths_op.cc` 里：

- 先导出枚举 `PreAttnAllToAllCommOp`
- 再调用 `ThsOpsInitRegistry::instance().initialize_all(m)`

而 `src/pybind/gemm_a2a_transpose.cc` 里通过静态注册，把本 op 的注册 lambda 放进 registry。

所以模块 import 时，`GemmAllToAllTranspose` 会自动出现在 `flux_ths_pybind` 里。

### 6.3 Python loader

`python/flux/cpp_mod.py` 做了三件事：

1. 预加载 native libs
2. import `flux_ths_pybind`
3. 从模块成员里取出：

```python
PreAttnAllToAllCommOp = _get_flux_member("PreAttnAllToAllCommOp")
GemmAllToAllTranspose = _get_flux_member("GemmAllToAllTranspose")
```

`python/flux/__init__.py` 再：

```python
from .cpp_mod import *
```

所以用户最终看到的是：

```python
import flux
flux.GemmAllToAllTranspose(...)
flux.PreAttnAllToAllCommOp.QKVPackA2A
```

而不是：

```python
torch.ops.flux.xxx
```

这点要明确。

---

## 7. Python 侧接口的真实语义

### 7.1 构造函数

Python 侧构造函数签名，按 pybind 的真实实现来看，核心参数是：

```python
flux.GemmAllToAllTranspose(
    tp_group,
    nnodes,
    sp_size,
    bs,
    seq,
    hidden_dim,
    head_dim,
    n_dim,
    input_dtype,
    output_dtype=None,
    transpose_weight=False,
    gqa=0,
    comm_op=flux.PreAttnAllToAllCommOp.A2ATranspose,
    max_num_comm_buf=1,
)
```

注意几个点：

- 传的是 `tp_group`，不是 `sp_group`
- `sp_size` 单独传
- `gqa > 0` 时只能配 `QKVPackA2A`
- 当前实现只接受 BF16

### 7.2 完整 fused 路径：`forward()`

如果你要跑完整：

```text
input shard -> qkv projection GEMM -> all2all/transpose
```

就用：

```python
outs = op.forward(
    input,
    weight,
    seq_lens_cpu=None,
    bias=None,
    outputs=None,
    input_scale=None,
    weight_scale=None,
    output_scale=None,
    fast_accum=False,
    num_comm_sm=-1,
    sm_margin=0,
)
```

输入 shape：

- `input`: `[bs, local_seq_len, hidden_dim]`
- `weight`: `[n_dim, hidden_dim]` 或 `[hidden_dim, n_dim]`

输出：

- `A2ATranspose`: 返回长度为 1 的 list
- `QKVPackA2A`: 返回 `[q, k, v]`

### 7.3 只跑通信：`pre_attn_qkv_pack_a2a()` / `pre_attn_a2a()`

如果 GEMM 在别处已经做完，而你只想复用它的 pre-attn 通信部分，那就不用 `forward()`，而是用：

- `pre_attn_qkv_pack_a2a(qkv_4d, ...)`
- `pre_attn_a2a(input_4d, ...)`

这两个接口要求输入已经是 4D：

```text
[bs, local_seq_len, nh, head_dim]
```

两者区别：

- `pre_attn_qkv_pack_a2a()`：输入是 packed QKV，一次输出三个 tensor
- `pre_attn_a2a()`：输入是单独的一段 head，只输出一个 tensor

测试里有明确例子：

- `apply_pack=True` 时直接 `pre_attn_qkv_pack_a2a`
- `apply_pack=False` 时把 Q/K/V 切开后分别调用 `pre_attn_a2a`

### 7.4 no-copy 路径

如果上层框架要自己管理 comm buffer，避免额外 D2D copy，可以用：

- `get_input_comm_buf(input, comm_buf_idx)`
- `pre_attn_qkv_pack_a2a_no_cpy(...)`
- `pre_attn_a2a_no_cpy(...)`
- `sp_group_barrier_all()`

典型模式是：

1. 先从 op 里拿到对称 comm buffer 视图
2. 用户自己 `copy_`
3. 用户自己调用 `sp_group_barrier_all()`
4. 再调用 `*_no_cpy()`

测试中已经这样用了。

这个设计的意义是：

- 给训练框架或 pipeline runtime 更大的调度自由度
- 可以把 local copy 与别的工作重排
- 也便于未来做多 comm buffer 的流水

---

## 8. 仓库中“接入训练框架”的真实样子

### 8.1 仓库中没有现成框架适配层

我在仓库里查到的情况是：

- 有 C++/CUDA 实现
- 有 pybind 暴露
- 有 Python import/re-export
- 有测试和调优脚本

但**没有**：

- 现成的 `nn.Module` 封装
- 现成的 `torch.autograd.Function`
- 现成的 Megatron/DeepSpeed adapter

因此当前这套实现对训练框架的真实接法，就是“框架自己包一层”。

### 8.2 测试脚本给出的接入范式

训练/测试侧的最小接法可以概括成：

```python
import flux
import torch.distributed as dist

dist.init_process_group(...)
TP_GROUP = dist.new_group(ranks=list(range(WORLD_SIZE)), backend="nccl")

flux.init_flux_shm(TP_GROUP)

op = flux.GemmAllToAllTranspose(
    TP_GROUP,
    NNODES,
    sp_size,
    bs,
    max_seq_len,
    hidden_dim,
    head_dim,
    qkv_out_dim,
    torch.bfloat16,
    output_dtype=torch.bfloat16,
    gqa=gqa,
    comm_op=flux.PreAttnAllToAllCommOp.QKVPackA2A,
)

q, k, v = op.forward(
    hidden_states,      # [bs, local_seq, hidden_dim]
    qkv_weight,         # [qkv_out_dim, hidden_dim]
    seq_lens_cpu=seq_lens_cpu,
    bias=bias,
    num_comm_sm=num_comm_sm,
    sm_margin=sm_margin,
)
```

也就是说，放进训练框架里时，它一般会位于：

- QKV projection 所在 layer 的 forward 内
- 取代“普通线性层 + all_to_all + transpose/unpack”这几步

### 8.3 `tp_group` 和 `sp_group` 的关系

这一点是接训练框架时最容易误解的地方。

在测试里：

- `sp_group` 是单独创建出来，给 torch reference 的 `all_to_all_single` 用的
- Flux op 构造时仍然传的是 `TP_GROUP`

原因不是测试写法随意，而是**C++ 实现本来就是这样设计的**：

- 它用 `TP_GROUP + sp_size` 自己在本地 node 内推导出 SP subgroup
- 并基于 `local_rank`/`sp_group_offset` 只拿自己 SP group 内的 peer buffer

因此如果你把它接到训练框架里，通常也应当：

- 让框架继续管理全局 TP group
- 构造这个 op 时传入 TP group
- 再额外告知 `sp_size`

而不是把一个单独的 SP subgroup 直接塞进去。

---

## 9. 训练框架接入时需要注意的几个约束

### 9.1 必须先 `init_flux_shm()`

如果不先做：

```python
flux.init_flux_shm(TP_GROUP)
```

后面的对称 buffer / peer memory 机制就没有初始化前提。

从实现上看，这一步会：

- 确保 CUDA context 已建立
- 如果编译启用了 NVSHMEM，就做 NVSHMEM 初始化

### 9.2 当前实现是 BF16-only

C++ 构造函数里直接检查：

- `input_dtype_ == BF16`
- `output_dtype_ == BF16`

所以训练框架不能把它直接当成 FP16/FP8 通用路径来用。

### 9.3 `QKVPackA2A` 和 `A2ATranspose` 的适用场景不同

- `A2ATranspose`：更接近普通 MHA 的 pre-attn transpose
- `QKVPackA2A`：给 GQA / packed QKV 的 path

并且：

- `A2ATranspose` 要求 `gqa == 0`
- `QKVPackA2A` 要求 `gqa > 0`

### 9.4 `seq_lens_cpu` 只支持 `QKVPackA2A`

如果训练框架里有不等长 sequence，需要注意：

- 只有 `QKVPackA2A` 支持这条路径
- `A2ATranspose` 不支持

### 9.5 生命周期和 stream 语义要自己兜住

在 `forward()` 之后，源码里有一段被注释掉的 `record_stream()` 逻辑，旁边还有说明：

> user need to insert the necessary wait_stream/record_stream to ensure that the inputs is not deallocated.

这说明：

- 当前实现虽然内部做了 `comm_stream_ -> main stream` 的 join
- 但如果上层框架要做更激进的 buffer 复用、跨 stream 生命周期管理
- 那就不能完全依赖这个 op 帮你兜底

尤其是：

- no-copy comm buffer
- 外部传入 `outputs`
- 临时 tensor 池复用

这些高级用法下，更应该由训练框架自己管理 stream/lifetime 语义。

---

## 10. 最终可以怎么理解这套封装

可以把它理解成一个三层封装：

### 第一层：device 侧

- 一个 CUTLASS GEMM kernel 负责算 QKV projection
- 一个通信 kernel 负责 all-to-all + transpose / qkv unpack

### 第二层：host 侧

- 负责分配对称 buffer
- 负责 barrier reset
- 负责 stream/event 编排
- 负责给 GEMM 和通信分别预留/调度 SM

### 第三层：Python/框架侧

- 以 `flux.GemmAllToAllTranspose` 类实例的形式持有这个 op
- 在模块 forward 里直接调用
- 根据需要选择 fused `forward()` 或 comm-only `pre_attn_*()`

所以它不是“Python 调一个普通算子函数”，而是：

> Python 持有一个长期存在的、内部带 peer buffer / barrier / stream 资源的运行时对象；
> 每次 forward 只是往这个运行时对象里提交一轮新的 GEMM + 通信任务。

这就是这个实现被封成 Python 接口并接入训练框架的本质。
