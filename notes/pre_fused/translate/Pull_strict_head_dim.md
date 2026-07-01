可以把 consumer 端理解成：同一个通信 tile，会被通信 kernel 同时投影到 3 个坐标系里。

1. 输出逻辑坐标系：我要产出哪一块结果。
2. 元素访问坐标系：这一块结果里的每个元素怎么逐个搬。
3. `producer-ready` 坐标系：为了安全读取，这一块结果在 producer 的 GEMM 平面上覆盖了哪些 tile，必须等哪些 barrier。

这 3 层是连在一起的，而且都由同一个 `tile_info` 驱动，见 `src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:237`、`src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:154`、`src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:91`。

## 1. Tile 定义先把“合法消费单元”限定成整 head

在 QKV-pack 路径里，host 传给 consumer 的通信 tile 形状是 `TILE_S=256`、`TILE_NH=4`，见 `src/gemm_a2a_transpose/ths_op/gemm_all2all_transpose.cc:431`。`get_tile_info()` 解出来的是：

- `seq_begin/seq_end`
- `nh_begin/nh_end`

见 `src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:237`。

关键点是：这里根本没有 `hd_begin/hd_end`。
也就是说，通信 tile 的定义本身就不是：

```text
[seq chunk] x [head chunk] x [head_dim sub-range]
```

而是：

```text
[seq chunk] x [head chunk] x [full head_dim]
```

所以“半个 head”在 tile 描述层面就不存在。

## 2. 索引分解把这个 tile 真正落实成“整 head 遍历”

真正搬数据的是 `pull_tile_to_local()`，见 `src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:154`。

它先定义：

- `tile_seq = seq_end - seq_begin`
- `tile_nh = nh_end - nh_begin`
- `vec_head_dim = head_dim / VEC_SIZE`
- `nelems = tile_nh * tile_seq * vec_head_dim`

然后把线性 `i` 分解成：

- `seq_idx`
- `nh_idx`
- `hd_idx`

见 `src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:188`。

这里最关键的是：`nh_idx` 的步长单位是 `vec_head_dim`。
也就是说，一个 head 的全部 `vec_head_dim` 元素没走完之前，`nh_idx` 不会加 `1`。

所以这套分解天然表达的是：

- 先定位第几个 `seq`
- 再定位第几个 `head`
- 然后在这个 `head` 的完整 `dim` 范围里走 `hd_idx`

它没有任何“head 内部切片”的状态变量。如果要支持半个 head，代码必须额外有 `hd_begin/hd_end` 一类边界，但这里完全没有。

## 3. barrier 映射把“整 head tile”反投影回 producer 的 GEMM 平面

在真正读取前，`wait_ready()` 会用同一个 `tile_info` 去算“这块输出 tile 在 producer 那边对应的是哪些 GEMM tile”，见 `src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:91`。

它做了 3 步。

1. 把全局 `seq_begin/seq_end` 转成 `remote_rank` 本地 GEMM 输出上的 `producer_m_begin/end`。
   见 `src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:103`。
2. 把输出侧的线性 head 区间 `[nh_begin, nh_end)` 映射回 producer packed QKV 布局里的输入 head 区间。
   这一步靠 `linear_out_nh_idx_to_input_nh_idx()`，见 `src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:71`、`src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:108`。
3. 再把输入 head 区间乘上 `head_dim`，变成 producer GEMM 的 N 轴像素区间：

```text
producer_n_begin = input_nh_begin * head_dim
producer_n_end = input_nh_end * head_dim
```

见 `src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:123`。

注意这里的 N 轴映射也是“head 索引 x head_dim”。
所以 barrier 等待的 N 范围，同样是按整 head 对齐出来的，不是任意 dim 子段。

之后再除以 `m_per_barrier / n_per_barrier`，得到 barrier 矩形并轮询所有 flag，见 `src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:125`。
producer 侧发布 flag 时只保证“这个 GEMM CTA tile 已写完且可见”，见 `src/gemm_a2a_transpose/sm90_evt.hpp:230`、`include/flux/cuda/system_barrier.hpp:45`。

## 4. 这 3 层是怎么共同工作的

可以把它看成同一个 tile 的三种视图：

- `get_tile_info()` 定义语义：这块 tile 是几个完整 head、几段 seq。
- `pull_tile_to_local()` 定义访问：按 `(seq, head, hd)` 去精确搬运，每个 head 都把 hd 从 `0` 走到 `head_dim-1`。
- `wait_ready()` 定义同步：把这几个完整 head 映射回 producer 平面，等覆盖到的 GEMM tile 全部 ready。

所以真正的约束链条是：

```text
tile 定义按 head
-> 元素访问按 head 完整展开
-> barrier 映射也按 head 边界回推
```

这就是 consumer 端为什么会“只会整条搬 `head_dim`”。

## 5. QKV-pack 路径里还有一个细节

在实际复制时，consumer 不是简单地把 `nh_idx` 当成 producer 的连续 head 编号，而是每个元素都重新判断它是 Q/K/V 哪一段，再算精确的 `input_nh_idx` 和输出指针 `q_ptr/k_ptr/v_ptr`，见 `src/gemm_a2a_transpose/pre_attn_qkv_pack_a2a_impls.cu:212`。

这意味着：

- 真正的数据读取地址是逐元素精确计算的。
- barrier 映射是按 tile 做的粗粒度等待。
- 在 tile 跨越 Q/K/V 段边界时，`wait_ready()` 的 N 区间可能是保守覆盖，但不会读错数据；它最多只是多等一点。

## 一句话收束

consumer 端不是“先有 producer 告诉你 `head_dim` 必须整条搬”，而是 consumer 自己先把通信 tile 定义成“按 head 切分”，再用按-head 的索引公式做精确读取，最后再把同样的按-head 区间映射到 barrier 网格上做同步。

producer 只负责发布“哪些 GEMM tile 现在可读了”，真正的“必须整 head 消费”是 consumer 自己这套 tile + index + barrier mapping 共同建立出来的。

如果你愿意，我下一步可以把这个过程进一步画成一张“单个 `remote_rank` 上一个 QKV-pack tile 的坐标流转图”，从 `linear_tile_idx -> tile_info -> wait_ready -> pull_tile_to_local`
