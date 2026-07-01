## 一、 comm_stream_ 的创建位置 (`高优先级 Stream`)

  gemm_all2all_transpose.cc:311-314（构造函数中）：

  CUDA_CHECK(cudaEventCreate(&comm_event_));
  CUDA_CHECK(cudaEventCreate(&ready_event_));
  CUDA_CHECK(cudaStreamCreateWithPriority(
      &this->comm_stream_, cudaStreamNonBlocking, get_highest_cuda_stream_priority()));

  两个关键 flag：
  - cudaStreamNonBlocking：这个 stream 与 null stream（stream 0）之间没有隐式同步。如果不加这个 flag，comm_stream 会被 PyTorch 默认 stream
  的每个操作串行化，完全无法重叠执行。

  - get_highest_cuda_stream_priority()：给 comm_stream 赋最高优先级, GPU scheduler 会优先调度 comm kernel 的 thread block，减少 GEMM → comm 的调度延迟。

  - 两个 event 也在这里一次性创建，整个 Op 对象生命周期内复用



## 二、 comm_stream_ 的传递链

  GemmAllToAllTransposeOpImpl::forward()
    └─ forward_impl(..., stream)         ← stream = at::cuda::getCurrentCUDAStream()
         ├─ cutlass_op->run(..., stream)  ← GEMM 在 PyTorch 当前 stream 上运行
         │
         ├─ a2a_transpose_impl(..., this->comm_stream_)      ← L634
         │    └─ pre_attn_all2all_transpose_impl(..., stream) ← stream = comm_stream_
         │         └─ kernel<<<..., stream>>>                 ← comm kernel 在 comm_stream_ 上
         │
         └─ qkv_pack_a2a_impl(..., this->comm_stream_)        ← L650
              └─ pre_attn_qkv_pack_a2a_impl(..., stream)      ← stream = comm_stream_
                   └─ pre_attn_qkv_pack_a2a_kernel<<<..., stream>>> ← L337

  comm_stream_ 是成员变量，不通过参数层层传递 GEMM stream，而是在 forward_impl 中直接作为独立 stream 传给通信路径。这保证了 GEMM 和通信可以在 GPU 上真正并行。



 GPU 执行时序:
    gemm_stream:  ──[reset]──[event_mark]──────[GEMM tile0][GEMM tile1]...[GEMM done]──(wait comm_event_)──
                                    ↑ fires
    comm_stream:  ──────(wait event)──(wait buf[0]==1)──[comm kernel(内部 wait_ready())]──[event_mark]──
                                                    ↑ first tile done

  最后 L654-655 的 cudaEventRecord(comm_event_) + cudaStreamWaitEvent(stream, comm_event_) 是收拢操作（join）：把 comm_stream 的完成信号注入回 GEMM
  stream，确保后续操作（例如 PyTorch 的输出张量使用）不会早于通信完成。


