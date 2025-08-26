# Triton Basics

在第一章中，我们通过 vector add 的例子初步了解了 Triton 的编程模型。本章将深入剖析 Triton 编程的核心概念，包括 Block、Program ID、元素映射、掩码机制等，为编写更复杂的 Triton 核函数打下坚实基础。

## **1. 核心概念总览**

Triton 的编程模型围绕“程序实例”（Program Instance）展开，每个程序实例负责处理数据的一个块（Block）。一个完整的计算任务由一个“网格”（Grid）构成，Grid 中包含了并行执行的多个 Program 实例。

```
          ┌──────────────────────────────────────────────────┐
          │                       Grid                       │
          │ ┌───────────┐  ┌───────────┐  ┌───────────┐      │
          │ │ Program 0 │  │ Program 1 │  │ Program 2 │ ...  │
          │ │  (pid=0)  │  │  (pid=1)  │  │  (pid=2)  │      │
          │ └─────┬─────┘  └─────┬─────┘  └─────┬─────┘      │
          │       │              │              │            │
          │ Processes      Processes      Processes          │
          │ Data Block #0  Data Block #1  Data Block #2      │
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
      ┌────────────────┐ ┌──────────────────┐      ┌──────────────────────────────────┐
Data: │Elements 0-1023 │ │Elements 1024-2047│ ...  │ Elements 9216-9999 (Valid)       │
      │ (A full block) │ │ (A full block)   │      │ -----------------------------    │
      └────────────────┘ └──────────────────┘      │Logically up to 10239 (Needs Mask)│
   ◄─ BLOCK_SIZE=1024 ─►                           └──────────────────────────────────┘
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

### **4.2 一维偏移量**

标准模式为 `基地址 + 局部索引序列`。

```python
pid = tl.program_id(0)
block_start = pid * BLOCK_SIZE
offsets = block_start + tl.arange(0, BLOCK_SIZE)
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
    rm = rm[:, None]
    rn = rn[None, :]
    
    # 3. 广播计算线性化后的2D偏移
    offsets = rm * N + rn
```

#### **4.3.1 核心技巧：使用 `None` 进行维度扩展**

在上面的代码中，`[:, None]` 和 `[None, :]` 是理解二维偏移量计算的关键。这是一种借鉴自 NumPy 的索引技巧，用于**增加新的维度**。

  * **`None` 的作用**: 在索引中，`None` 是 `np.newaxis` 的别名。它的作用是在指定位置插入一个长度为 1 的新维度。
  * **`:` 的作用**: 表示选取当前维度的所有元素。

**图示理解:**

假设有一个一维张量 `x = [10, 20, 30]`，其 `shape` 为 `[3]`。

1.  **`x[:, None]`**: 在第 1 维（从0开始计数）增加一个新维度。

      * `shape` 从 `[3]` 变为 `[3, 1]`.

    <!-- end list -->

    ```
    x = [10, 20, 30]   ─── x[:, None] ───►   [[10],
                                             [20],
                                             [30]]
    ```

2.  **`x[None, :]`**: 在第 0 维增加一个新维度。

      * `shape` 从 `[3]` 变为 `[1, 3]`.

    <!-- end list -->

    ```
    x = [10, 20, 30]   ─── x[None, :] ───►   [[10, 20, 30]]
    ```

在我们的 `matrix_offset_demo` 例子中，我们正是利用这个技巧，将一维的行索引 `rm` (shape `[BLOCK_M]`) 转换成二维的列向量 (shape `[BLOCK_M, 1]`)，并将一维的列索引 `rn` (shape `[BLOCK_N]`) 转换成二维的行向量 (shape `[1, BLOCK_N]`)。这样就为下一步的广播计算做好了准备。

#### **4.3.2 广播机制的深层解析：复制与平铺**

当一个 `shape` 为 `[M, 1]` 的张量（列向量）和一个 `shape` 为 `[1, N]` 的张量（行向量）进行算术运算时，Triton/NumPy 的广播机制会遵循一套严格的规则来使它们的形状“兼容”。

这个过程并非凭空扩展，我们可以将其理解为一个\*\*虚拟的“复制”或“平铺”\*\*过程：

1.  **比较维度**: 算术操作符（如 `+`）会从后向前比较两个张量的维度。

      * 张量A (`rm*N`) 的 `shape`: `[M, 1]`
      * 张量B (`rn`) 的 `shape`: `[1, N]`

2.  **匹配规则**: 如果两个维度的大小不同，但其中一个为 `1`，则大小为 `1` 的那个维度会被**虚拟地复制**，直到其大小与另一个张量的对应维度相匹配。

**图示分解广播的“复制”过程**

让我们用一个具体的例子，假设 `BLOCK_M=4`, `BLOCK_N=3`，并且 `rm*N` 和 `rn` 的值如下：

**第一步：原始输入 (Original Inputs)**
我们有两个张量，它们的形状不匹配，无法直接进行逐元素相加。

```
  rm * N (shape [4, 1])      +         rn (shape [1, 3])
  ┌───────┐                         ┌─────────────────┐
  │  100  │                         │   5     6     7 │
  │  200  │                         └─────────────────┘
  │  300  │
  │  400  │
  └───────┘
```

**第二步：虚拟复制 (Virtual Replication)**
为了使它们的形状变为可兼容的 `[4, 3]`，广播机制会进行如下操作：

  * 对于 `rm * N` (shape `[4, 1]`)，它会在**水平方向（列方向）虚拟复制2次**。
  * 对于 `rn` (shape `[1, 3]`)，它会在**垂直方向（行方向）虚拟复制3次**。

<!-- end list -->

```
    rm*N after virtual replication        rn after virtual replication
       (Logical shape [4, 3])                (Logical shape [4, 3])
  ┌───────────────────────┐           ┌───────────────────────┐
  │  100   100   100      │           │    5     6     7      │
  │  200   200   200      │           │    5     6     7      │
  │  300   300   300      │           │    5     6     7      │
  │  400   400   400      │           │    5     6     7      │
  └───────────────────────┘           └───────────────────────┘
```

> **重要说明**: 这并非一个实际的内存复制操作，所以不会产生额外的内存开销。它只是一个逻辑上的概念，帮助我们理解计算规则。硬件可以直接根据原始的行、列向量计算出最终结果。

**第三步：逐元素相加 (Element-wise Addition)**
现在两个逻辑上的张量形状完全相同 (`[4, 3]`)，可以进行标准的逐元素相加了。

```
            Final `offsets` (shape: [4, 3])
  ┌───────────────────────────────────────────────┐
  │  100+5,   100+6,   100+7   ->   105, 106, 107 │
  │  200+5,   200+6,   200+7   ->   205, 206, 207 │
  │  300+5,   300+6,   300+7   ->   305, 306, 307 │
  │  400+5,   400+6,   400+7   ->   405, 406, 407 │
  └───────────────────────────────────────────────┘
```

通过 `None` 扩展维度，再利用广播的“虚拟复制”机制，我们用几行矢量化代码就高效地生成了整个块的所有内存地址，而无需编写任何循环。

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

## **9. 调试技巧**

使用 `tl.device_print` 可以在设备端（GPU）打印张量或标量的值，是调试的利器。注意它有性能开销，只应用于调试阶段。

```python
@triton.jit
def debug_kernel(x_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    
    # 通常只在某个特定的program中打印，避免信息爆炸
    if pid == 0:
        tl.device_print("pid= ", pid)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        tl.device_print("first 4 offsets= ", offsets[0:4])
```