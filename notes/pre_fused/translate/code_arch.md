## 一、Key insight


### 1.1、`producer tile 已经可读”的发布动作融合进 epilogue`

当前这套 pre-attention gemm + all2all 的“融合”，本质上不是把 all_to_all 搬进 CUTLASS epilogue，而是把“producer tile 已经可读”的发布动作融合进 epilogue，真正的 SP->TP 数据搬运和 transpose 仍然在独立通信 kernel 里做。这个边界在 gemm_v3_pre_attn_a2a_transpose_kernel.hpp:59、sm90_evt.hpp:122、pre_attn_a2a_transpose_impls.cu:64、


### 1.2、关键结构 `host + epilogue + comm 部分`

当前仓库里的 pre-attn 路径并不是“GEMM epilogue 直接 peer-store 做 all2all”，而是“GEMM epilogue 只做本地写回 + ready 发布，通信 kernel 再按需从 peer buffer pull 并重排”。这一点要先钉死，否则在 cutedsl 里会走错架构方向。

  - (1) epilogue 侧只做两件事：正常写回 D，然后在 store 完成后发布本 rank 的 tile-ready。见 src/gemm_a2a_transpose/gemm_v3_pre_attn_a2a_transpose_kernel.hpp#L59、src/
    gemm_a2a_transpose/sm90_evt.hpp#L102、dev_md/ulysses_pre_fused/comm/Sm90AuxSetReady.md#L11。

    GEMM producer 层在 gemm_v3_pre_attn_a2a_transpose_kernel.hpp:105 把标准 EVT_D 外包一层 Sm90AuxSetReady，并在 gemm_v3_pre_attn_a2a_transpose_kernel.hpp:206 只把“本 rank 的本地
    barrier 指针”注入 epilogue thread args

    `ready 发布逻辑都在 sm90_evt.hpp:194 的 ConsumerStoreCallbacks::end()：先算 CTA tile 的线性 tile_idx，再 tma_store_wait<0>()，最后 Barrier::arrive_inc(...)。visit() 只是透传数值，不改 D`



  - (2) 通信侧是独立 kernel。它先把自己的消费 tile 映射回 producer GEMM 的 (M,N) 矩形，再等待那块矩形对应的所有 barrier，最后从 input_ptrs[remote_rank] 读数据并写本地输出。见 src/
    gemm_a2a_transpose/pre_attn_a2a_transpose_impls.cu#L63、src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu#L90、dev_md/ulysses_pre_fused/comm/
    wait_ready_and_pull_tile_to_local.md#L5。



  - (3) host 侧真正预先固定的是“对称 buffer + pointer table + barrier 网格规则”，不是元素级映射表。这个思想和 post-attn 文档是一致的。见 src/gemm_a2a_transpose/ths_op/
    gemm_all2all_transpose.cc#L145、src/gemm_a2a_transpose/ths_op/gemm_all2all_transpose.cc#L548、dev_md/ulysses_post_fused/comm/note_pre_compute_coord.md#L5。

   host/runtime 层在 gemm_all2all_transpose.cc:484 做四件事：分配对称 gemm_output / barrier buffer、选型 hparams、reset barrier、按 GEMM stream + comm stream 的顺序发起 producer/
    consumer


  - (4) 注意 ！！ QKVPack 和普通 A2ATranspose 的区别不在 producer，而在 consumer 映射协议：QKVPack 额外有 linear_out_nh_idx_to_input_nh_idx() 和 cusum_seq_lens，见 pre_attn_qkv_pack_a2a_impls.cu:71


## 二、单独迁移 `epilogue callback`, 等价 `Sm90AuxSetReady` ：正常 store 完成后，按 producer GEMM tile 的 row-major flatten 写本地 barrier


### !! 理解 ！！

pre-attn 路径里的 Sm90AuxSetReady 只做一件事：在“当前 producer GEMM CTA tile 的 D-store 真正完成之后”，把这个 producer tile 按 row-major flatten 成一个本地 barrier slot，然后置 ready。它不解码 bs/seq/nh/hd，不算 dst_rank，也不做 peer-write 地址计算。这些更复杂的坐标变换，只在你要把 epilogue 扩成“直接按目标布局写数据或写目标 barrier”时才需要。


！！！ 这里辅助的 `tile 坐标转换逻辑` 定义在下面这些代码文件中

    - sm90_evt.hpp:194
    - gemm_v3_pre_attn_a2a_transpose_kernel.hpp:206
    - pre_attn_a2a_transpose_impls.cu:75


### 2.1、`peer-write` 的 `tile coord` 计算

#### (1) 从 producer GEMM 全局坐标解码

```
  m_global = m_tile * TM + dm;
  n_global = n_tile * TN + dn;

  bs_idx        = m_global / local_seq_src;
  src_seq_local = m_global % local_seq_src;
  seq_global    = seq_offset[src_rank] + src_seq_local;

  input_nh = n_global / head_dim;
  hd       = n_global % head_dim;
```


#### (2) A2ATranspose 的映射

```
  dst_rank      = input_nh / local_nheads;
  dst_local_nh  = input_nh % local_nheads;

  dst_offset =
    (((bs_idx * local_nheads + dst_local_nh) * seq_total + seq_global) * head_dim + hd);

```


#### (3) QKVPack 的映射，直接用当前 linear_out_nh_idx_to_input_nh_idx() 的逆过程即可

```
  q_span = local_q_nheads * world_size;
  k_span = local_k_nheads * world_size;

  if (input_nh < q_span) {
    buf = Q; x = input_nh;
    dst_rank = x / local_q_nheads;
    dst_local_nh = x % local_q_nheads;
  } else if (input_nh < q_span + k_span) {
    buf = K; x = input_nh - q_span;
    dst_rank = x / local_k_nheads;
    dst_local_nh = x % local_k_nheads;
  } else {
    buf = V; x = input_nh - q_span - k_span;
    dst_rank = x / local_v_nheads;
    dst_local_nh = x % local_v_nheads;
  }

  dst_offset =
    (((bs_idx * seq_total + seq_global) * local_heads_of_buf + dst_local_nh) * head_dim + hd);
```


### !! 注意 ！！

`destination barrier tile` 定义成 (bs, src_rank-segmented seq tile, local_head tile)，不要直接用全局 seq tile。这样不会跨 source-rank seq shard，
和 post-attn 文档里 `“tile 不跨 shard”` 这个约束是一致的 dev_md/ulysses_post_fused/comm/note_pre_compute_coord.md#L164


```
  seq_tile  = (seq_global - seq_offset[src_rank]) / COMM_TILE_S;
  head_tile = dst_local_nh / COMM_TILE_H;

  tile_id =
    (((bs_idx * total_src_seq_tiles) + src_seq_tile_prefix[src_rank] + seq_tile)
      * num_head_tiles_per_dst_rank
      + head_tile);
```


`src_seq_tile_prefix[r] = sum_{i<r} ceil_div(local_seq_i, COMM_TILE_S) 由 host 预计算下发；如果是固定长度 seq，可退化成 src_rank * tiles_seq_per_rank`




## 二、 整体时序中的通信粒度

