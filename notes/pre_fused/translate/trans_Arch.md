## 一、代码模块

(1) GEMM mainloop（GMMA + TMA 流水线）
    - CUTLASS CollectiveBuilder 生成
    - `不需要手写移植，用 CuTe DSL 的标准 GEMM 模板即可`

(2) 自定义 Epilogue（D 写回 + barrier 发布
    - sm90_evt.hpp + gemm_v3_pre_attn_a2a_transpose_kernel.hpp
    - `核心移植项：需要在 CuTe DSL 的 epilogue 尾部插入等价逻辑`

(3) 通信 kernel（pull + transpose / QKVPack）
    - pre_attn_a2a_transpose_impls.cu + pre_attn_qkv_pack_a2a_impls.cu
    - 不涉及 CUTLASS，纯 CUDA kernel，可以直接复用或独立重写
    - `需要在 cutedsl 中实现`

(4) Host 编排（双 stream 流水线）
    - gemm_all2all_transpose.cc
    - `大部分可复用，只需替换 GEMM kernel 的启动方式`

(5) OpRegistry + 代码生成
    - gen_gemm_a2a_transpose.cc + 注册机制
    - 需要适配，但属于构建系统层面

融合边界在 epilogue 的 store-tail，不在 K-loop mainloop。因此`移植的核心工作量集中在 （自定义 epilogue callback）`，其余模块要么可复用，要么走标准路径



## 二、自定义 Epilogue — 核心移植项

这是整个移植中`唯一需要深度重写的部分`

当前实现的三层结构

  1. DispatchPolicy 修改 (gemm_v3_pre_attn_a2a_transpose_kernel.hpp:63-69)：

  using DispatchPolicy = Sm90TmaWarpSpecialized<
      /*StagesC=*/1, /*StagesD=*/1, ...>;  // StagesD 压到 1

1. 为什么 `StagesD = 1`：tma_store_wait<0>() 等待"所有 in-flight TMA store 完成"。`如果 StagesD > 1，多个 tile 的 store 同时 in-flight，tma_store_wait<0>() 就无法精确对应"当前 tile 已写完"，barrier flag 会提前发布`。

2. EVT 融合链 (sm90_evt.hpp)：

```
  CustomEVT = Sm90EVT<Sm90AuxSetReady, EVT_D>

  EVT_D = alpha * acc  (或 beta * C + alpha * acc)
      ↓ 写 D 到 global memory
  Sm90AuxSetReady::visit() = 透传，不改值
  Sm90AuxSetReady::end() = 核心副作用：
      (1) tile_idx = tile_layout(m, n)    // row-major flatten
      (2) tma_store_wait<0>()             // 确保 TMA store 落到 gmem
      (3) Barrier::arrive_inc(flag)       // release 语义写 barrier
```

3. Barrier 内存语义 (system_barrier.hpp)：

  Producer: __syncthreads() → fence.acq_rel.sys → red.relaxed.sys.global.add
  Consumer: ld.global.acquire.sys → spin until == 1 → __syncthreads()


### 2.1、CuTe DSL 移植方案：`不需要照搬 CUTLASS 的 EVT 模板写法，但需要保留同一个语义挂点：final store 完成之后，再 release ready。`

#### 步骤 2.1：标准 D 写回

  // CuTe DSL 风格的 epilogue store
  // 假设 acc 是 mma 的输出 fragment
  auto D = make_tensor(make_gmem_ptr(ptr_D), make_shape(M, N), stride_D);
  auto tDgD = local_tile(D, tile_shape, make_coord(m_tile, n_tile));

  // alpha * acc (+ beta * C)
  auto result = alpha * acc;  // 或 beta * C + alpha * acc
  copy(result, tDgD);         // store D to global memory

#### 步骤 2.2：等待 store 完成

  根据 CuTe DSL 的 store 方式，有两种情况：

  - 如果用 st.global（同步 store）：store 指令本身保证数据写入 L2，不需要额外等待。但仍需要 fence.acq_rel.sys 确保对其他 GPU 可见。
  - 如果用 TMA async store：需要 tma_store_wait<0>() 或等价的 cute::cp_async_wait_all()。


#### 步骤 2.3：发布 barrier flag

  这部分与 CUTLASS 无关，是纯 PTX 操作，可以直接搬过来：

```
  // coord_related.md 中已经抽象出的独立模块
  struct ProducerBarrierGrid {
      int m_tiles, n_tiles;
      __device__ int flatten(int tile_m, int tile_n) const {
          return tile_m * n_tiles + tile_n;
      }
  };
```

```
  // epilogue 尾部插入
  __syncthreads();                    // CTA 内同步
  if (threadIdx.x == 0) {
      int tile_idx = grid.flatten(m_tile, n_tile);
      // release 语义：fence + atomic add
      asm volatile("fence.acq_rel.sys;\n");
      asm volatile("red.relaxed.sys.global.add.s32 [%0], %1;\n"
                   : : "l"(barrier_ptr + tile_idx), "r"(1));
  }
```

#### 步骤 2.4：`关键约束 — store pipeline 深度`

如果 CuTe DSL 的 epilogue 使用多级 store pipeline（类似 StagesD > 1），你需要确保 barrier 发布时对应 tile 的数据确实已落入 global memory。最安全的做法是：

  - 单级 store pipeline（等价于 StagesD = 1）：每个 CTA 一次只做一个 tile 的 store，store 完成后立即发 flag
  - 如果需要多级 pipeline，则必须区分"哪一级完成了"，复杂度显著上升

  建议：移植时先用单级 store，性能验证通过后再考虑优化。



#### 完整的 CuTe DSL epilogue 伪代码

```
  template <typename Element>
  __device__ void custom_epilogue_with_barrier(
      Element* ptr_D, int M, int N,
      int tile_m, int tile_n,         // CTA tile 坐标
      int TM, int TN,                 // tile 尺寸
      float alpha,
      auto const& acc,                // mma 输出 fragment
      int* barrier_ptr,               // 本 rank 的 barrier buffer
      int num_tiles_n)                // N 方向 tile 数
  {
      // (1) 标准 epilogue 计算
      auto result = alpha * acc;

      // (2) Store D to global memory
      // ... CuTe DSL store 逻辑 ...

      // (3) 确保 store 完成
      // 如果是 TMA store:
      //   tma_store_wait<0>();
      // 如果是 st.global:
      //   不需要额外等待，但需要 fence

      // (4) 发布 barrier flag（等价 Sm90AuxSetReady::end()）
      __syncthreads();
      if (threadIdx.x == 0) {
          int tile_idx = tile_m * num_tiles_n + tile_n;
          asm volatile("fence.acq_rel.sys;\n");
          asm volatile("red.relaxed.sys.global.add.s32 [%0], %1;\n"
                       : : "l"(barrier_ptr + tile_idx), "r"(1));
      }
  }
```


## 三、通信 Kernel — 可直接复用

pre_attn_a2a_transpose_impls.cu 和 pre_attn_qkv_pack_a2a_impls.cu 是纯 CUDA kernel，不依赖 CUTLASS 的任何组件。它们只依赖：

  - ld.global.acquire.sys 读 barrier flag（PTX 内联汇编）
  - 标准的 CUDA thread/block 编程模型
  - 对称 buffer 的指针（由 host 端提供）

移植动作：可以直接复用。

通信 kernel 的工作方式（等 barrier → pull → transpose）与 GEMM kernel 的实现技术无关。只要 GEMM 侧按相同的 tile_m × tile_n 粒度写 barrier flag，通信
   kernel 就能正确工作。

唯一需要注意的约束：`新 GEMM kernel 的 tile shape 必须与传给通信 kernel 的 m_per_barrier / n_per_barrier 一致`。这是 use_OpRegistry_to_decouple.md 中强调的"通道 3：tile_shape — Producer-Consumer 间的唯一契约"。


## 四、Host 编排 — 小幅适配

  gemm_all2all_transpose.cc 中的 forward_impl() 需要的改动：

#### 可完全复用的部分（约 80%）

  - 对称 buffer 分配（init_output_buffer、init_barrier_buffer、init_group_sync_buffer）
  - 双 stream 编排（sp_group_barrier_all → reset_barrier → sp_group_barrier_all → GEMM → comm → join）
  - 通信 kernel 的启动（a2a_transpose_impl / qkv_pack_a2a_impl）
  - CUStreamWaitValue 硬件级首 tile 等待


#### 需要修改的部分

##### 1. GEMM kernel 的获取和启动方式：

  1. 当前通过 OpRegistry 分发：
  auto meta = get_gemm_meta(...);
  auto hparams = OpRegistry::instance().get_hparams(meta, rt_config);
  auto cutlass_op = OpRegistry::instance().get_op(meta, hparams);
  cutlass_op->run(gemm_args, workspace, stream);

  1. CuTe DSL 替代方案有两种：

    - 方案 A：将 CuTe DSL kernel 包装成 GemmOperatorBase 子类，注册到 OpRegistry。对 .cc 完全透明，改动最小。
    - 方案 B：绕过 OpRegistry，直接在 .cc 中 launch CuTe DSL kernel。需要修改 forward_impl() 中的 kernel 获取/启动逻辑。

##### 2. tile shape 的获取方式：

  2. 当前从 hparams.tile_shape() 获取，传给通信 kernel 作为 m_per_barrier / n_per_barrier。CuTe DSL 的 tile shape 需要以同样的方式暴露给 host。

##### 3. barrier workspace size：

  3. 当前由 cutlass_op->get_barrier_workspace_size(gemm_args) 返回。CuTe DSL 需要提供等价函数：ceil_div(M, tile_m) * ceil_div(N, tile_n) * sizeof(int)。

##### 4. SM margin：

  4. 当前通过 hw_info.sm_count = total_SM - sm_margin 限制 GEMM 使用的 SM 数。CuTe DSL 需要等价的机制（通常通过 grid size 控制）。



## 五、构建系统适配

  当前的构建流程：

  gen_gemm_a2a_transpose.cc → 枚举 (GemmMeta × GemmHParams) → 生成 .cu → 编译注册

  CuTe DSL 的构建方式取决于上面方案 A 或 B 的选择：

  - 方案 A（接入 OpRegistry）：需要编写新的代码生成器，为 CuTe DSL kernel 生成注册代码
  - 方案 B（直接 launch）：不需要代码生成，但需要在 .cc 中处理 tile shape 的编译期/运行时选择


## 六、代码架构

```
  cutedsl_gemm_a2a_transpose/
  ├── producer_barrier_protocol.hpp      # m_tiles/n_tiles、flatten()、workspace size
  ├── epilogue_ready_callback.hpp        # 等价 Sm90AuxSetReady 的 store + barrier 逻辑
  ├── consumer_barrier_mapper.hpp        # wait_ready() 的坐标逆映射（从现有代码复用）
  ├── gemm_kernel.cu                     # CuTe DSL GEMM + 自定义 epilogue
  ├── comm_kernel.cu                     # 直接复用现有 pre_attn_a2a_transpose_impls.cu
  └── host_orchestrator.cc               # 适配后的 forward_impl()
```

核心原则：`barrier 协议（producer_barrier_protocol.hpp）是 producer 和 consumer 之间的唯一契约`。
只要`两侧按相同的 (tile_m, tile_n) → row-major flatten → flag index 规则操作`，整个系统就能正确运行