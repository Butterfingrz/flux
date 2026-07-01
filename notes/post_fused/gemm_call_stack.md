## 目录分层

- 构建入口在 `CMakeLists.txt:1`。这里先调用生成器 `gen_a2a_transpose_gemm` 产出注册用 `.cu`，再把 `post_attn_a2a_transpose_impls.cu`、生成出来的 register 文件、`tuning_config/*.cu` 一起编译进 `flux_cuda_all_to_all_gemm`。
- 通信内核 ABI 在 `post_attn_a2a_transpose_impls.hpp:22`。`PostAttnAll2AllParams` 是整个通信阶段的统一参数包，里面放了输入指针、远端输出 buffer 指针数组、barrier 指针数组、动态 seq 的前缀和、`a2a_signal` 等。
- 真正的通信 kernel 在 `post_attn_a2a_transpose_impls.cu:169`。这里有三条主线：
  - `post_attn_all2all_transpose_kernel`：处理 `transpose` 模式。
  - `post_attn_all2all_kernel`：处理 `a2a_only` 固定长度模式。
  - `post_attn_all2all_dyn_seq_kernel`：处理 `a2a_only` 动态长度模式。
- Torch/C++ 运行时通信封装在 `post_attn_all_to_all_transpose_op.h:32` 和 `post_attn_all_to_all_transpose_op.cc:43`。它负责分配对称通信 buffer、准备 device 侧指针数组、初始化 barrier/sync 状态，并根据 option 选择调用哪类通信 kernel。
- 融合算子入口在 `all_to_all_transpose_gemm_kernel.h:29` 和 `all_to_all_transpose_gemm_kernel.cc:294`。这里把 `PostAttnAllToAllTransposeOp` 和 `GemmWithBarirer` 组合起来，形成完整的 `forward/post_attn_a2a/gemm_only/profiling` API。
- GEMM 侧的 Flux/CUTLASS 适配在 `gemm_v3_post_attn_a2a_transpose_kernel.hpp:36`。它把 `A2ATransposeGemmKernelArguments` 转成 CUTLASS/Flux 可执行的 GEMM 参数，并额外把 `barrier_buffer`、`rank/world_size`、`m_per_barrier` 传进去。
- 最底层 SM90 定制 kernel 在 `sm90_consumer_gemm_tma_warpspecialized_cooperative.hpp:90`。这是从 CUTLASS cooperative kernel 改出来的“consumer GEMM”，重点不是换了 GEMM 算法，而是让 GEMM 在消费每个 `M-chunk` 前等待通信侧 barrier。
- 调优配置在 `config_a2a_transpose_gemm_kernel_sm90_H800_tp8_nnodes1.cu:23`，只登记少量预选 hparams。
- 生成器在 `gen_a2a_transpose_gemm.cc:23`。它枚举 `meta + hparams` 搜索空间，构建期生成注册代码。也就是说，这个目录一部分 op 不是手写注册，而是 build 时生成。

## 运行时调用链

```text
Python/pybind
-> AllToAllTransposeGemmOp::forward
-> AllToAllTransposeGemmOpImpl::forward_impl
-> a2a_op.run(...)
-> post_attn_a2a_(transpose|dyn)_impl(...)
-> 通信 kernel 把数据写入对称 comm buffer，并更新 barrier/signal
-> gemm_op.forward(...)
-> OpRegistry 选中对应 GemmV3/Sm90 kernel
-> Sm90ConsumerGemmUniversal 边等 barrier 边消费 comm buffer 做 GEMM
```

关键同步机制有两层：

- 启动级同步：通信 kernel 一启动就把 `a2a_signal` 置 `1`，`post_attn_a2a_transpose_impls.cu:180`；GEMM 提交前通过 `CUStreamWaitValue` 等这个信号，`all_to_all_transpose_gemm_kernel.cc:271`。
- 数据块级同步：通信 kernel 每写完一个 `tile/chunk`，就更新远端 barrier；SM90 GEMM kernel 在处理对应 `M tile` 前执行 `SystemBarrier::wait_eq/WarpBarrier::wait_eq`，`sm90_consumer_gemm_tma_warpspecialized_cooperative.hpp:533`。这才是真正实现“边通信边计算”的关键。

## 最值得注意的设计点

- `PostAttnAllToAllTransposeOp` 本质上是“通信运行时对象”，不是单纯 wrapper。它管理对称内存、device pointer table、barrier buffer、sync buffer，见 `post_attn_all_to_all_transpose_op.cc:167`。
- 通信 kernel 的 grid 大小固定取设备 SM 总数，但只有最后 `num_comm_sm` 个 block 真正工作，前面的 block 直接 return，见 `post_attn_a2a_transpose_impls.cu:172`。这说明它在用“保留部分 SM 给通信”的方式和 GEMM 分工。
- `GemmWithBarirer` 名字虽然拼错了，但职责很清楚：通过 `OpRegistry` 按 `meta + runtime_config + hparams` 选 GEMM 实现，再把 barrier/signal 等额外参数拼进 `A2ATransposeGemmKernelArguments`，见 `all_to_all_transpose_gemm_kernel.cc:113`。
- `a2a_only` 和 `transpose` 不是两套完全分离的系统，而是共享同一套调度/封装骨架，只在输入布局解释、通信 kernel 分支和 `comm_op meta` 上分化。
- 这个目录里的 `ths_op` 还不是最终 pybind 暴露点；真正 Python 绑定在目录外的 `a2a_transpose_gemm.cc:27`。所以这里更像“算子核心实现层”。
