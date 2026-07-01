  为什么主结论是“不改 mainloop”

  - 当前 pre-attn 融合的边界就是“本地写回 + ready 发布”，真正的 A2A pull/transpose 仍在独立通信 kernel，中间边界在 code_arch.md:11。
  - producer 侧的 ready 发布被明确挂在 epilogue 最外层：gemm_v3_pre_attn_a2a_transpose_kernel.hpp:59 把 Sm90AuxSetReady 包在 EVT_D 外面；真正发布发生在 sm90_evt.hpp:230 的
    ConsumerStoreCallbacks::end()，而不是 mainloop 中。
  - consumer 侧等待的是 CTA tile 对应的 barrier 网格，只依赖 tile_m/tile_n，不依赖 mainloop_stage。host 从 gemm_all2all_transpose.cc:541 取 tile_m/tile_n，再在
    gemm_all2all_transpose.cc:626 传给通信 kernel；consumer 在 pre_attn_a2a_transpose_impls.cu:75 和 pre_attn_qkv_pack_a2a_impls.cu:124 只是按 m_per_barrier/n_per_barrier 去映射
    barrier。
  - QKVPack 和普通 A2A 的差别本来就不在 producer，更不在 mainloop，而在 consumer 映射协议；这一点文档已经点明，code_arch.md:37。对应实现也在 pre_attn_qkv_pack_a2a_impls.cu:71。

  对 cutedsl 的实际含义

  - 你不需要照搬 CUTLASS 的 EVT 模板写法，但需要保留同一个语义挂点：final store 完成之后，再 release ready。
  - 如果 cutedsl 的 epilogue 是普通 st.global 写回，不一定需要 tma_store_wait<0>()；但仍要保证“所有线程的 D 写回先发生，再写 barrier”。当前仓库的 release/acquire 语义在
    system_barrier.hpp:45。
  - 如果 cutedsl 的 D 写回也是异步 TMA/类似 DMA 路径，那你需要的是“等 store engine 完成”的等价物；这依然是 store-tail 问题，不是 K-mainloop 问题。
  - 当前 CUTLASS 路径把 StagesD 压到 1，见 gemm_v3_pre_attn_a2a_transpose_kernel.hpp:63。这属于 epilogue/store pipeline 选择，不等于要改 mainloop。最多只会通过 shared-memory carveout
    影响 auto stage/tuning，见 cutlass_v3_builder.hpp:490。

  只有这几种情况才需要动 mainloop 或 kernel skeleton

  - 你想把 ready 粒度提前到 K-chunk / partial tile，而不是“完整 D tile 可读”。这已经不是当前文档的协议，必须改 mainloop/ownership。
  - 你的 cutedsl stream-K/split-K 实现里，一个输出 tile 由多个 CTA 分段产生，且没有“最终归并后再 release”的明确挂点。这时要改的是 final-owner 逻辑，仍不是普通 GMMA 主循环公式。
  - 你的 cutedsl 没有独立 epilogue/store tail，store 逻辑被揉进 kernel 主体。这时可能需要改 kernel 骨架，但建议仍把 ready 发布放在“最终 store 之后”的尾部，不要塞进 K-loop。