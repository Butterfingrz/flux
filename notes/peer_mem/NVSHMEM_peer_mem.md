# NVSHMEM Peer Memory 创建逻辑分析

## 核心结论

这里的“peer memory”不是通过 `cudaIpcGetMemHandle` / `cudaIpcOpenMemHandle` 这种句柄交换做出来的，也不是后面 `shm_open` 那套 host shared memory，而是直接用 **NVSHMEM 的 symmetric heap** 分配 GPU 内存，然后把“同一个对称对象”在其他本地 PE 上的地址解析成当前 rank 可直接访问的 GPU 指针。

更准确地说：

- `nvshmem_create_tensor` 创建的是“本 rank 自己拥有的一块对称 GPU buffer”。
- `nvshmem_create_tensor_list` 在此基础上，进一步把“本节点内每个 peer 的对应对称 buffer”解析成当前 rank 可直接使用的 GPU 指针列表。
- 它依赖的是 **NVSHMEM 的 symmetric memory model**，而不是 CUDA IPC handle 交换。

## 相关代码位置

- `src/ths_op/flux_shm.cc:55-58`：`check_nvshmem_init`
- `src/ths_op/flux_shm.cc:62-92`：`nvshmem_create_tensor`
- `src/ths_op/flux_shm.cc:95-146`：`nvshmem_create_tensor_list`
- `src/ths_op/flux_shm.cc:380-406`：`init_flux_shm`
- `src/ths_op/flux_shm.cc:276-360`：`cudaipc_create_tensor_list`
- `src/a2a_transpose_gemm/ths_op/post_attn_all_to_all_transpose_op.cc:170-177`：调用侧把返回值当作 node-local symmetric buffers
- `src/coll/ths_op/dis_scatter_forward.cc:312-319`：调用侧用 `nvshmem_ptr` 访问远端 symmetric object

## 1. 执行前提：NVSHMEM 运行时必须先初始化

`nvshmem_create_tensor` 和 `nvshmem_create_tensor_list` 一开始都会调用 `check_nvshmem_init()`：

```cpp
FLUX_CHECK(nvshmemx_init_status() >= NVSHMEM_STATUS_IS_INITIALIZED)
```

也就是说，这两个函数并不会负责初始化 NVSHMEM，它们要求外部先调用 `init_flux_shm(pg)`。

`init_flux_shm(pg)` 的逻辑是：

1. 先执行 `cudaFree(0)`，确保当前 rank 的 CUDA context 已经建立。
2. rank 0 调用 `nvshmemx_get_uniqueid(&id)` 生成一个唯一的 NVSHMEM world id。
3. 通过外部 `ProcessGroup` 的 `broadcast_cpu` 把这个 id 广播给所有 rank。
4. 调用 `nvshmemx_set_attr_uniqueid_args(rank, nranks, &id, &init_attr)` 填好初始化参数。
5. 调用 `nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &init_attr)` 正式初始化 NVSHMEM。
6. 最后检查 `nvshmem_my_pe() == rank`，要求 NVSHMEM PE 编号与 PG rank 对齐。

这一步非常关键。后续 `nvshmem_create_tensor_list` 在做 peer 地址推导时，默认就是基于这个全局 PE 编号体系在工作。

## 2. `nvshmem_create_tensor`：创建一块本地拥有的 symmetric GPU buffer

这个函数的关键逻辑很直接：

### 2.1 计算字节数

它先根据 `shape` 和 `dtype` 计算：

- `element_size`
- `count`
- `size = element_size * count`

并且要求 `size != 0`。

### 2.2 调用 NVSHMEM 分配 symmetric heap

分配前先执行一次：

```cpp
at::cuda::device_synchronize();
```

然后根据 `init_zero` 选择：

- `nvshmem_calloc(count, element_size)`：分配并清零
- `nvshmem_malloc(size)`：只分配，不清零

这里拿到的 `ptr` 不是普通 `cudaMalloc` 返回的地址，而是 **NVSHMEM symmetric heap 上的 GPU 内存地址**。如果失败，代码会提示你增大 `NVSHMEM_SYMMETRIC_SIZE`。

### 2.3 用 `at::from_blob` 包成 Tensor

分配完成后，代码没有做任何数据复制，而是直接：

```cpp
return at::from_blob(ptr, shape, deleter, option_gpu);
```

也就是说，返回的 `torch::Tensor` 只是对这块 NVSHMEM 内存的一个 Tensor view。

### 2.4 生命周期与释放

这个 Tensor 的 deleter 会：

1. 切回创建时的 `current_device`
2. 再做一次 `device_synchronize()`
3. 调用 `nvshmem_free(ptr)`

因此，这个 Tensor 是 **owning tensor**，它拥有并负责释放本 rank 上这块 symmetric buffer。

### 2.5 这个函数本身并没有“收集 peer”

这是理解上的关键点：

- `nvshmem_create_tensor` 只是创建了“当前 rank 的本地对称对象”。
- 它没有去枚举别的 rank，也没有返回一个 peer pointer list。
- 它真正提供的是：一块未来可以被其他 PE 通过 NVSHMEM 语义访问的对称内存。

后续如果别的地方需要拿远端地址，通常会再调用：

```cpp
nvshmem_ptr(local_ptr, peer_rank)
```

源码里就有这种用法，例如 `dis_scatter_forward.cc` 中：

```cpp
args.internal_ptrs[i] = nvshmem_ptr(this->internal_buffer[comm_buffer_id].data_ptr(), peer_rank);
```

所以 `nvshmem_create_tensor` 更像是“为后续 peer access 准备一块 symmetric object”。

## 3. `nvshmem_create_tensor_list`：把 symmetric object 解析成 peer memory 列表

这个函数才是“直接构造 peer memory 视图”的核心。

### 3.1 先获取 node-local team 信息

它会取出：

- `local_world_size = nvshmem_team_n_pes(NVSHMEMX_TEAM_NODE)`
- `rank = nvshmem_my_pe()`
- `local_rank = nvshmem_team_my_pe(NVSHMEMX_TEAM_NODE)`

这说明它处理的是 **本节点范围内** 的 peer，而不是整个 world 的所有 rank。

### 3.2 每个 rank 只分配一块自己的 symmetric buffer

和 `nvshmem_create_tensor` 一样，这里也只调用一次：

- `nvshmem_calloc(count, element_size)` 或
- `nvshmem_malloc(size)`

拿到一个本地 `ptr`。

注意：**每个 rank 只分配自己那一块**。这个函数并不会在当前 rank 上额外为每个 peer 再分配一份显存。

### 3.3 构造本节点所有 peer 的 Tensor 列表

然后进入：

```cpp
for (int i = 0; i < local_world_size; i++)
```

这段循环的目标不是“多次分配内存”，而是“把本节点每个 peer 对应的那块对称对象，都包装成一个 Tensor 放进返回列表”。

### 3.4 通过 `rank_offset` 推导 peer 的全局 PE

代码用了：

```cpp
int rank_offset = rank - local_rank;
int rank_global = i + rank_offset;
```

也就是把“本节点 local rank”映射回“全局 PE 编号”。

源码注释说明原本想用：

```cpp
nvshmem_team_translate_pe(NVSHMEMX_TEAM_NODE, local_rank, NVSHMEM_TEAM_WORLD)
```

但这里“runs this call nvshmem failure, don't know why”，所以作者改成了手动推导。

这意味着此实现隐含依赖一个假设：

- **同一个节点上的全局 rank/PE 编号是连续的。**

如果这个假设不成立，`rank_global = i + rank_offset` 就会出错。

### 3.5 本 rank 的那一项：直接包装本地指针

如果 `rank == rank_global`，说明这一项对应当前 rank 自己。

此时它做的是：

```cpp
at::from_blob(ptr, shape, deleter, option_gpu)
```

这和 `nvshmem_create_tensor` 一样，是一个 owning tensor，负责在析构时 `nvshmem_free(ptr)`。

### 3.6 其他 peer 的那一项：通过 `nvshmem_ptr` 解析远端地址

如果不是自己，就执行：

```cpp
void *rptr = nvshmem_ptr(ptr, rank_global);
FLUX_CHECK(rptr != nullptr);
tensors.emplace_back(at::from_blob(rptr, shape, option_gpu));
```

这里的语义是：

- `ptr` 代表“当前这次对称分配得到的那个 symmetric object”
- `rank_global` 是目标 PE
- `nvshmem_ptr(ptr, rank_global)` 返回“这个 symmetric object 在目标 PE 上对应那块内存，在当前 rank 看起来的可直接访问地址”

这一步就是把“远端 peer 的对称内存”变成了当前 rank 上可直接使用的 GPU 指针。

这也是为什么这里可以称为 peer memory：

- 当前 rank 得到的不是 handle
- 也不是中转描述符
- 而是一个可直接包装成 Tensor 的 GPU 指针 `rptr`

### 3.7 远端 Tensor 是 non-owning view

远端这一项用的是：

```cpp
at::from_blob(rptr, shape, option_gpu)
```

没有自定义 deleter，所以它本质上只是一个 non-owning Tensor view。

这很合理，因为：

- 当前 rank 并不拥有远端那块内存
- 真正负责释放它的，应该是远端 rank 上对应的本地 owning tensor

### 3.8 返回值的真实含义

最终返回的是一个长度为 `local_world_size` 的 `std::vector<torch::Tensor>`。

它的含义不是：

- “当前 rank 创建了 `local_world_size` 块 GPU buffer”

而是：

- “当前 rank 拿到了本节点所有 rank 对应 symmetric buffer 的 Tensor 视图”

因此：

- 每个 rank 真正拥有的只有自己那一块
- 返回列表里的其他项只是 peer pointer 包装出来的远端视图

调用方也确实是这么使用它的。例如：

```cpp
// flux_create_tensor_list return the symm bufs within node
this->comm_output_buffer_ = this->comm_output_buffers_[this->local_rank_];
```

这里明确说明它返回的是 node-local 的 symmetric buffers 列表。

## 4. 为什么它不需要像 CUDA IPC 那样交换 handle

这正是 NVSHMEM 路径和 CUDA IPC 路径最本质的区别。

### CUDA IPC 路径

`cudaipc_create_tensor_list` 的逻辑是：

1. `cudaMalloc` 本地分配显存
2. `cudaIpcGetMemHandle` 导出 handle
3. `all_gather` 收集所有 rank 的 handle
4. `cudaIpcOpenMemHandle` 打开远端内存
5. 用 `at::from_blob` 包装打开后的指针

也就是说，CUDA IPC 是：

- 显式导出句柄
- 显式交换句柄
- 显式打开句柄

### NVSHMEM 路径

`nvshmem_create_tensor_list` 则是：

1. 每个 rank 对称分配自己的 symmetric buffer
2. 当前 rank 根据目标 PE 调用 `nvshmem_ptr(ptr, pe)`
3. NVSHMEM runtime 返回该 symmetric object 在目标 PE 上的可访问地址
4. 直接包成 Tensor

也就是说，NVSHMEM 走的是：

- 对称分配
- 运行时地址解析
- 直接得到 peer pointer

它不需要显式 handle 交换，因为“对象身份”是由 symmetric memory model 保证的，而不是靠外部传播 `cudaIpcMemHandle_t`。

## 5. 这段实现隐含的几个关键约束

### 5.1 只覆盖 node-local peer

因为它只遍历 `NVSHMEMX_TEAM_NODE`，返回的 tensor list 只覆盖本节点内的 PE。

这也是为什么调用侧经常把它当作“本节点内的对称 buffer 列表”使用。

### 5.2 假设本节点 rank 在全局 PE 中连续

`rank_offset = rank - local_rank` 这段手工映射不是通用解法，而是建立在特定 rank 排布假设上的。

### 5.3 远端 Tensor 不负责释放

返回列表中：

- 本 rank 对应的 tensor 是 owning 的
- 其他 peer 对应的 tensor 是 non-owning 的

因此远端内存的生命周期取决于远端 rank 是否还持有它自己的 owning tensor。

### 5.4 分配和释放前后都做了同步

代码在分配前、释放时都调用了 `device_synchronize()`。

这不是 peer memory 本身的必要定义，而是实现上采取的保守做法，目的是避免还在被 GPU 使用的 buffer 过早参与 NVSHMEM heap 操作。

### 5.5 从实现方式看，它依赖对称分配语义

虽然这里没有额外写明“必须所有 rank 以相同顺序调用”，但从它使用 `nvshmem_malloc/calloc/free` 的方式可以看出，它把这些 API 当作 symmetric object 的构造/析构机制在使用。

所以更准确地说，这些 helper 不是普通内存分配器，而是“构造对称 peer buffer 视图”的封装。

## 6. 一句话总结

`nvshmem_create_tensor` 负责在 NVSHMEM symmetric heap 上创建“当前 rank 自己拥有、可被其他 PE 访问”的 GPU buffer；`nvshmem_create_tensor_list` 则进一步通过 `nvshmem_ptr(ptr, peer_rank)` 把本节点内其他 PE 上对应的 symmetric object 解析成当前 rank 可直接访问的 GPU 指针列表，因此它创建出来的不是 CUDA IPC handle 体系下的 peer memory，而是 **NVSHMEM symmetric memory model 下的 peer pointer 视图**。
