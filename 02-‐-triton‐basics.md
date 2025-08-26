# Triton Basics

在第一章中，我们通过 vector add 的例子初步了解了 Triton 的编程模型。本章将深入剖析 Triton 编程的核心概念，包括 Block、Program ID、元素映射、掩码机制等，为编写更复杂的 Triton 核函数打下坚实基础。

## **1. 核心概念总览**

Triton 的编程模型围绕“程序实例”（Program Instance）展开，每个程序实例负责处理数据的一个块（Block）。一个完整的计算任务由一个“网格”（Grid）构成，Grid 中包含了并行执行的多个 Program 实例。

```
          ┌──────────────────────────────────────────────────┐
          │                  Grid (网格)                      │
          │ ┌───────────┐  ┌───────────┐  ┌───────────┐      │
          │ │ Program 0 │  │ Program 1 │  │ Program 2 │ ...  │
          │ │  (pid=0)  │  │  (pid=1)  │  │  (pid=2)  │      │
          │ └─────┬─────┘  └─────┬─────┘  └─────┬─────┘      │
          │       │              │              │            │
          │   处理数据块 #0      处理数据块 #1    处理数据块 #2   │
          └──────────────────────────────────────────────────┘
```

这种模型的关键在于，开发者只需聚焦于单个 Program 如何处理一个 Block 的逻辑。

## **2. Program 与 BLOCK\_SIZE**

### **2.1 什么是 Program？**

在 Triton 中，**Program** 是计算的基本单位，概念上对应于 CUDA 的线程块（Thread Block）。但编程范式有所不同：

  * **CUDA**: 开发者需要思考每个线程（thread）的具体行为。
  * **Triton**: 开发者只需思考每个 Program 实例如何以**矢量化**的方式处理一整块数据。

<!-- end list -->

```python
@triton.jit
def my_kernel(..., BLOCK_SIZE: tl.constexpr):
    # 这段代码由Grid中的每个Program实例并行执行一次
    pid = tl.program_id(axis=0)  # 获取当前Program的ID
    # ... 后续代码以矢量化方式处理 BLOCK_SIZE 个元素
```

### **2.2 `BLOCK_SIZE` 的含义**

`BLOCK_SIZE` 定义了每个 Program 实例在某个维度上处理的元素数量。它必须是一个**编译时常量（`tl.constexpr`）**，因为编译器需要利用这个值进行循环展开、指令调度等静态优化。

`BLOCK_SIZE` 的选择直接决定了 Grid 的构成：

```python
BLOCK_SIZE = 1024  # 每个Program处理1024个元素

# 如果总张量大小为10000，则需要的Program数量为：
# grid_size = triton.cdiv(10000, 1024) = 10
# 这意味着Triton会启动10个Program实例来完成任务。
```

**关系图示:**

```
        ┌──────────┐   ┌──────────┐           ┌───────────────────────────────┐
Grid:   │ Program 0│   │ Program 1│    ...    │           Program 9           │
        │  (pid=0) │   │  (pid=1) │           │            (pid=9)            │
        └─────┬────┘   └─────┬────┘           └──────────────┬────────────────┘
              │              │                               │
              ▼              ▼                               ▼
      ┌────────────────┐ ┌────────────────┐      ┌───────────────────────────────┐
Data: │ 元素 0 - 1023   │ │ 元素 1024-2047 │ ...  │   元素 9216 - 9999 (有效)       │
      └────────────────┘ └────────────────┘      │  逻辑上处理到10239 (需 Mask)    │
      ◄── BLOCK_SIZE=1024 ──►                    └───────────────────────────────┘
```

## **3. Program ID (pid)**

Program ID (`pid`) 是每个 Program 实例在其 Grid 中的唯一坐标。

### **3.1 一维情况**

对于向量等一维数据，通常使用一维 Grid。

```python
@triton.jit
def linear_kernel(..., n_elements, BLOCK_SIZE: tl.constexpr):
    # 获取当前Program的ID (0, 1, 2, ...)
    pid = tl.program_id(axis=0)
    
    # 基于pid计算本Program负责的数据块的起始位置
    block_start = pid * BLOCK_SIZE
```

### **3.2 多维情况**

Triton 支持最多三维的 Program 网格，非常适合处理矩阵和高维张量。

```python
@triton.jit
def matrix_kernel(..., M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # 从二维Grid中获取行、列方向的pid
    pid_m = tl.program_id(axis=0)  # 行 program ID
    pid_n = tl.program_id(axis=1)  # 列 program ID
    
    # 计算本Program负责的2D数据块的左上角坐标
    row_start = pid_m * BLOCK_M
    col_start = pid_n * BLOCK_N
```

**主机端启动代码 (Host Code):**

```python
grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
matrix_kernel[grid](..., M, N, BLOCK_M=32, BLOCK_N=32)
```

## **4. Offset (偏移量) 机制**

Offset 是一个包含了当前 Program 需要访问的所有元素在内存中精确地址的张量。

### **4.1 `tl.arange` 的作用**

`tl.arange(start, end)` 创建一个一维的、连续的整数张量，是构建所有偏移量模式的基础。

```python
indices_0_to_7 = tl.arange(0, 8)      # -> [0, 1, 2, 3, 4, 5, 6, 7]
even_indices = tl.arange(0, 8) * 2    # -> [0, 2, 4, 6, 8, 10, 12, 14]
```

### **4.2 一维偏移量**

标准模式为 `基地址 + 局部索引序列`。

```python
pid = tl.program_id(0)
block_start = pid * BLOCK_SIZE
offsets = block_start + tl.arange(0, BLOCK_SIZE)
# offsets 结果: [block_start, block_start+1, ..., block_start+BLOCK_SIZE-1]
```

### **4.3 二维偏移量**

处理二维数据时，利用类似 NumPy 的广播（Broadcasting）机制来高效生成二维偏移量网格。

```python
@triton.jit
def matrix_offset_demo(matrix_ptr, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    
    # 1. 创建一维的行、列索引
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    
    # 2. 扩展维度以启用广播
    rm = rm[:, None]  # shape: [BLOCK_M, 1]
    rn = rn[None, :]  # shape: [1, BLOCK_N]
    
    # 3. 广播计算线性化后的2D偏移（行优先存储）
    offsets = rm * N + rn
```

**广播过程图示分解:**

这个过程可以通过下面的图示来分解理解。假设 `BLOCK_M=4`, `BLOCK_N=8`：

1.  **初始一维索引:**
    `rm` (shape `[4]`) -\> `[r, r+1, r+2, r+3]`
    `rn` (shape `[8]`) -\> `[c, c+1, c+2, c+3, c+4, c+5, c+6, c+7]`

2.  **维度扩展 (`[:, None]` 和 `[None, :]`)**
    `rm` 变为列向量 `(shape [4, 1])`，`rn` 变为行向量 `(shape [1, 8])`。

3.  **广播计算 `offsets = rm * N + rn`**
    Triton的广播机制生效，将两个向量“扩展”成一个完整的二维矩阵。

    ```
            +───────────────── rn (shape: [1, 8]) ──────────────────►
            │
            │             [c,    c+1,    c+2,   ...,   c+7]
            │
    rm * N  ┌───────────┬─────────────────────────────────────────────┐
    (shape  │   r*N     │   r*N+c,    r*N+c+1,    ...,    r*N+c+7     │
    [4, 1]) │ (r+1)*N   │ (r+1)*N+c, (r+1)*N+c+1, ...,  (r+1)*N+c+7   │
            │ (r+2)*N   │ (r+2)*N+c, (r+2)*N+c+1, ...,  (r+2)*N+c+7   │
            │ (r+3)*N   │ (r+3)*N+c, (r+3)*N+c+1, ...,  (r+3)*N+c+7   │
            └───────────┴─────────────────────────────────────────────┘
                               最终 `offsets` (shape: [4, 8])
    ```

通过这种方式，我们用几行矢量化代码就高效地生成了整个块的内存地址。

## **5. Mask (掩码) 机制**

### **5.1 为何需要 Mask？**

当数据总大小不是 `BLOCK_SIZE` 的整数倍时，最后的 Program 会计算出越界的 `offsets`。Mask 是一个布尔张量，用于屏蔽对这些越界地址的内存操作，从而保证程序的正确性。

### **5.2 基本 Mask 用法**

```python
@triton.jit
def mask_demo(x_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    
    # 1. 创建掩码：只有在张量范围内的偏移为True
    mask = offsets < n_elements
    
    # 2. 带掩码加载：只从有效地址读取，对越界地址填充`other`指定的值
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    
    result = x * 2
    
    # 3. 带掩码存储：只向有效地址写入数据
    tl.store(output_ptr + offsets, result, mask=mask)
```

### **5.3 多维 Mask**

与二维 Offset 类似，二维 Mask 也通过广播生成。

```python
# 假设 rm, rn 是一维的行、列索引
mask_2d = (rm < M)[:, None] & (rn < N)[None, :]
```

## **6. 内存访问模式**

### **6.1 内存合并访问 (Coalesced Access)**

GPU 访存性能的关键在于内存合并。当一个线程束（Warp）中的线程同时访问物理上连续的内存地址时，硬件能将这些访问合并为一次或少数几次大的内存事务。`pid * BLOCK_SIZE + tl.arange(...)` 的模式天然地促使编译器生成合并访问的代码。

### **6.2 高级抽象 `tl.make_block_ptr`**

手动计算多维 `offsets` 和 `mask` 既繁琐又易错。Triton 提供了更高级的抽象 `tl.make_block_ptr`。它将关于内存访问的结构化信息（基地址、形状、步长等）完整地传递给编译器，使其能进行更深层次的优化。在处理二维及以上数据时，推荐使用此方法。

```python
# 使用make_block_ptr的2D加载
block_ptr = tl.make_block_ptr(
    base=matrix_ptr,
    shape=(M, N),
    strides=(N, 1),
    offsets=(pid_m * BLOCK_M, pid_n * BLOCK_N),
    block_shape=(BLOCK_M, BLOCK_N),
    order=(1, 0)
)
# load函数会自动处理边界检查，无需手动创建mask
block = tl.load(block_ptr, boundary_check=(0, 1)) 
```

## **7. 实践示例**

### **7.1 带步长的向量操作**

```python
@triton.jit
def strided_add_kernel(..., n_elements, stride_x, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    
    # 基础元素索引
    element_indices = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    
    # 应用步长计算实际内存偏移
    x_offsets = element_indices * stride_x
    
    mask = element_indices < n_elements
    x = tl.load(x_ptr + x_offsets, mask=mask)
    # ...
```

### **7.2 条件处理**

Triton 使用 `tl.where` 来进行矢量化的条件判断，避免使用对GPU性能不友好的`if`语句。

```python
@triton.jit
def conditional_kernel(..., threshold, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    
    x = tl.load(x_ptr + offsets, mask=mask)
    
    # 条件判断：大于threshold的元素乘2，否则保持不变
    condition = x > threshold
    result = tl.where(condition, x * 2.0, x)
    
    tl.store(output_ptr + offsets, result, mask=mask)
```

## **8. 常见模式总结**

### **8.1 一维处理模式**

```python
pid = tl.program_id(0)
offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
mask = offsets < n_elements
data = tl.load(ptr + offsets, mask=mask)
# ... process data ...
tl.store(out_ptr + offsets, result, mask=mask)
```

### **8.2 二维处理模式 (手动偏移)**

```python
pid_m, pid_n = tl.program_id(0), tl.program_id(1)
rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
mask = (rm < M) & (rn < N)
offsets = rm * N + rn
block = tl.load(ptr + offsets, mask=mask)
```
