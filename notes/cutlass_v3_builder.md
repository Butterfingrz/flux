## 一、 cutlass_v3_builder.hpp 架构深度分析

### 文件定位与职责

这个文件是 Flux 框架中的 CUTLASS GEMM 构建器层，位于 Flux 自定义类型系统和 NVIDIA CUTLASS 库之间。它的核心职责是：

> 将 Flux 的声明式 GEMM 描述 (GemmMeta + GemmHParams) 翻译为 CUTLASS 可实例化的 Collective 类型。

整体架构分为三层：

```
┌─────────────────────────────────────────────┐
│  用户层:  GemmMeta + GemmHParams            │  ← Flux 的声明式描述
├─────────────────────────────────────────────┤
│  构建器层: cutlass_v3_builder               │  ← 本文件
│    Params 类型 → default_*_params() →       │
│    build_collective_*()                     │
├─────────────────────────────────────────────┤
│  实现层:  CUTLASS CollectiveMma /           │  ← NVIDIA CUTLASS 库
│           CollectiveEpilogue                │
└─────────────────────────────────────────────┘
```

---

### 第一部分：类型参数容器（Params Types，L84–312）

#### 核心设计模式 — `ToTypesTupleMixin`（L88–102）

```cpp
template <template <class...> class DerivedTpl>
struct ToTypesTupleMixin {
  static constexpr auto to_tuple(DerivedTpl<Ts...>)  → cute::tuple<TypeWrapper<Ts>...>
  static constexpr auto from_tuple(cute::tuple<TypeWrapper<Ts>...>) → DerivedTpl<Ts...>
};
```

这是一个 CRTP mixin，让空的模板类（纯类型载体，无运行时存储）可以：
- 将自身的模板参数序列打包为 `cute::tuple`
- 从 `cute::tuple` 还原为原始类型

配合 `DEFINE_PARAMS_FIELD` 宏（L118–123），每个 Params 类型的字段都具备：
- **读取**：`params.element_a()` 返回 `make_declval<ElementA>()`（编译期类型查询）
- **更新**：`params.element_a(TypeWrapper<NewType>{})` 返回一个 **新的 Params 对象**，仅替换该字段

这实现了 **函数式不可变更新**——修改一个字段不影响原对象，而是返回类型参数不同的新对象。这是整个文件最核心的设计模式。

#### Params 类型层级

```
BaseMainloopParams<ElementA, LayoutA, ElementB, LayoutB, Accumulator>
    ↓ 继承
MainloopParams<Base, DispatchPolicy, TileShape, TiledMma,
               CopyA, SmemLayoutA, SmemCopyA, TransformA,
               CopyB, SmemLayoutB, SmemCopyB, TransformB>

BaseEpilogueParams<ElementC, LayoutC, ElementD, LayoutD, Accumulator>
    ↓ 继承
Sm80EpilogueParams<Base, ThreadEpilogueOp, SmemLayout, R2S, S2R, R2G>
Sm90EpilogueParams<Base, DispatchPolicy, TileShape, EpiTileMN,
                   FusionCallbacks, G2S, SmemLayoutC, S2R, S2G,
                   SmemLayoutD, R2S, CopyAtomC, R2R>
```

`BaseMainloopParams`（L125–154）封装 GEMM 输入的基本信息：
- 矩阵 A/B 的元素类型和全局内存布局
- 累加器类型
- 自动推导对齐（128-bit 对齐）和 stride 类型

`MainloopParams`（L163–206）在 Base 基础上增加 SM90 mainloop 所需的全部细节：
- `DispatchPolicy`：流水线策略（Stages、ClusterShape、Schedule）
- `TileShape`：CTA 级别 tile 大小
- `TiledMma`：MMA 指令映射
- A/B 各自的全局→共享内存拷贝（`GmemTiledCopy`）、共享内存布局 atom（`SmemLayoutAtom`）、共享→寄存器拷贝（`SmemCopyAtom`）、数据变换（`Transform`）

Sm80 vs Sm90 EpilogueParams 反映了两代架构 epilogue 的本质差异：
- Sm80（L258–277）：线程级 epilogue，基于 R2S→S2R→R2G 拷贝链
- Sm90（L279–312）：TMA-based 异步 epilogue，引入 `FusionCallbacks`（融合操作）、双向 copy ops（G2S/S2G/S2R/R2S/R2R）

---

### 第二部分：默认参数工厂函数（L316–676）

这是文件的核心——一组 `constexpr` 工厂函数，根据 `GemmMeta` 和 `GemmHParams` 自动推导出完整的 Params 对象。

#### `base_mainloop_params(meta, hparams)`（L322–338）

从 `meta.dtype()` 和 `meta.gemm_layout()` 提取：
- 元素类型：`_FP16` → `cutlass::half_t`，`_BF16` → `cutlass::bfloat16_t`，`_E4M3` → `cutlass::float_e4m3_t` 等
- 布局：`_RCR` → A=RowMajor, B=ColumnMajor（即 TN 格式）
- 特殊处理 Grouped GEMM：布局类型变为指针（`LayoutA*`），支持每组不同 stride

#### `default_kernel_schedule(meta, hparams)`（L416–467）

这是调度策略的决策树，非常关键：

```
Grouped GEMM?
├── Yes → Block-scale?
│   ├── Yes → KernelPtrArrayTmaWarpSpecializedCooperativeFP8BlockScaledAccum<M,N>
│   │         (M,N 由 blockscale_M/N 的 Row/Col vs Block 决定)
│   └── No  → FP8? → KernelPtrArrayTma...CooperativeFP8FastAccum
│             else → KernelPtrArrayTma...Cooperative
├── No, FP8 + Block-scale?
│   └── Yes → KernelTmaWarpSpecializedCooperativeFP8BlockScaledAccum<M,N>
└── No → Dense GEMM
    ├── FP8 + fast_accum?
    │   ├── PingPong → KernelTma...PingpongFP8FastAccum
    │   └── else    → KernelTma...CooperativeFP8FastAccum
    └── else
        ├── PingPong → KernelTma...Pingpong
        └── else    → KernelTma...Cooperative
```

关键设计点：
- **FP8 FastAccum**：FP8 输入时使用快速累加变体，减少累加器精度转换开销
- **Block-scale**：支持逐行/逐块的 FP8 量化缩放，模板参数 `<M,N>` 编码了 M/N 维度的缩放粒度
- **PingPong vs Cooperative**：Cooperative 让多个 warp group 协作完成一个 tile；PingPong 让两个 warp group 交替执行 mainloop 和 epilogue，提高流水线利用率

#### `default_mainloop_params(meta, hparams)`（L470–524）

SM80 路径直接调用 `default_sm80_mainloop_params`，手工指定所有参数（L363–412）：
- 固定 `TiledMMA` 为 4×2 warp 布局，64×64×16 atom tile
- CP.ASYNC 全局拷贝，swizzled 共享内存布局
- K-dim 必须为 32

SM90 路径（L479–523）使用 CUTLASS `CollectiveBuilder`（L495–508）来自动推导：
- 将 Flux 参数映射为 `CollectiveBuilder` 模板参数
- `CollectiveBuilder` 内部根据架构、数据类型、tile shape 自动选择最优的 TMA copy、MMA atom、smem layout
- 结果 `Mma::*` 类型被提取回 `MainloopParams`

`StageCountType`（L490–493）体现了弹性设计：`mainloop_stage == 0` 时使用 `StageCountAutoCarveout`，自动根据剩余 smem（扣除 epilogue 占用 `EpiSmemSize`）计算最大 stage 数。

#### Epilogue 工厂函数（L526–676）

`default_sm80_epilogue_params`（L539–579）：
- Swizzled smem layout 用于高效 bank-conflict-free 访问
- 特殊处理 InterNode ReduceScatter：使用 PreSwizzle 布局（L551–553），因为跨节点通信需要连续内存

`default_sm90_epilogue_params`（L595–665）：
- FP8 或 block-scale 场景使用 `ScaledLinCombPerRowBiasEltActAmaxAux` 融合：在 epilogue 中完成 scale、bias、activation、amax 计算，避免额外 kernel launch
- 非 FP8 场景使用简单的 `LinearCombination`
- 同样通过 CUTLASS `CollectiveBuilder` 自动推导底层参数

---

### 第三部分：Collective 构建函数（L678–740）

```cpp
build_collective_mainloop(MainloopParams<Ts...>) → CollectiveMma<...>
build_collective_epilogue(Sm80EpilogueParams<Ts...>) → Epilogue<...>
build_collective_epilogue(Sm90EpilogueParams<Ts...>) → CollectiveEpilogue<...>
```

这些函数将 Params 对象的类型参数 **直接展开** 为 CUTLASS Collective 类型的模板参数。它们是最终的"装配"步骤——将构建器的输出对接到 CUTLASS 内核。

重载的 `build_collective_epilogue` 通过参数类型（Sm80 vs Sm90）自动分发到正确的 CUTLASS epilogue 类型。

---

### 设计哲学总结

1. **编译期全决策**：所有类型推导都在编译期完成（`constexpr` + `make_declval` + `decltype`），零运行时开销。Params 类型无运行时存储（空类）。
2. **函数式类型编程**：通过 `to_tuple` / `from_tuple` + `tuple_replace_item` 实现不可变更新，用户可以拿到默认 Params 后只替换需要定制的字段：
   ```cpp
   auto params = default_mainloop_params(meta, hparams);
   auto custom = params.tiled_mma(TypeWrapper<MyCustomMma>{});
   ```
3. **两级抽象**：`Base*Params` 提供数据类型层面的抽象（与架构无关），`MainloopParams` / `Sm90EpilogueParams` 提供架构相关的完整配置。这允许上层代码在数据类型确定后延迟决定架构细节。
4. **Builder 模式 + 策略模式**：`default_*_params` 函数是 builder，内部的决策树（FP8/block-scale/PingPong 等）是策略选择。用户既可以使用默认策略，也可以通过字段替换注入自定义策略。
5. **架构隔离**：SM80 和 SM90 的差异被封装在各自的 Params 类型和工厂函数中，上层通过 `meta.arch()` 的 `if constexpr` 分支透明切换，调用者无需关心底层差异。
