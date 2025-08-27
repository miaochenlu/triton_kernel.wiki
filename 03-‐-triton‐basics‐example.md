# Example: Outer Vector Add Block

> Add a row vector to a column vector.
>
> Uses two program block axes. Block size `B0` is always less than the vector `x` length `N0`.
>
> Block size `B1` is always less than vector `y` length `N1`.

math:

$$z_{j, i} = x_i + y_j\text{ for } i = 1\ldots N_0,\ j = 1\ldots N_1$$


Pytorch:

```python
def add_vec_block_spec(x: Float32[100,], y: Float32[90,]) -> Float32[90, 100]:
    return x[None, :] + y[:, None]
```

Triton:

```python

@triton.jit
def add_vec_block_kernel(
    x_ptr, y_ptr, z_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr
):
    """
    Blocked version of outer vector addition: z[j,i] = x[i] + y[j]
    
    This kernel processes large vectors in smaller blocks for parallel execution.
    Multiple blocks run simultaneously to cover the entire output matrix.
    
    Block Grid Visualization (example: N0=100, N1=90, B0=32, B1=32):
    
    Vector x (length=100):  [x0, x1, x2, ..., x99]
    Vector y (length=90):   [y0, y1, y2, ..., y89]
    
    Output matrix z (90×100) is divided into blocks:
    
         x-blocks: |  0  |  1  |  2  | (each B0=32 wide)
                   |0-31|32-63|64-99|
    y-blocks: ----+----+----+----+
         0  (0-31)| blk| blk| blk|
         1 (32-63)| blk| blk| blk|
         2 (64-89)| blk| blk| blk|
    
    Each block computes a B1×B0 submatrix of the full result.
    """
    
    # Get current block IDs for both axes
    # block_id_x: which x-block (0, 1, 2, ...)
    # block_id_y: which y-block (0, 1, 2, ...)
    block_id_x = tl.program_id(0)
    block_id_y = tl.program_id(1)

    # Calculate starting indices for this block in global coordinates
    # Example: block_id_x=1, B0=32 → block_start_x=32 (elements 32-63)
    block_start_x = block_id_x * B0
    block_start_y = block_id_y * B1 

    # Create local indices within this block (relative to global arrays)
    # off_x: [block_start_x, block_start_x+1, ..., block_start_x+B0-1]
    # off_y: [block_start_y, block_start_y+1, ..., block_start_y+B1-1]
    off_x = block_start_x + tl.arange(0, B0)
    off_y = block_start_y + tl.arange(0, B1)
    
    # Calculate 2D memory offsets for the output matrix
    # 
    # WHY N0 and not B0?
    # The output matrix has GLOBAL dimensions N1×N0 (90×100 in example)
    # Memory layout is row-major: each row has N0=100 elements
    # 
    # For position (row, col) in GLOBAL matrix:
    # linear_index = row * N0 + col
    # 
    # Example memory layout (N0=100):
    # Row 0: [elem0,   elem1,   ..., elem99  ] ← 100 elements
    # Row 1: [elem100, elem101, ..., elem199 ] ← next 100 elements  
    # Row 2: [elem200, elem201, ..., elem299 ] ← next 100 elements
    #
    # If we used B0 instead of N0, we'd get wrong memory addresses
    # because B0=32 ≠ N0=100 (actual row width)
    off_z = off_y[:, None] * N0 + off_x[None, :]

    # Create boundary masks for both dimensions
    # Some blocks may extend beyond the actual vector boundaries
    # Example: if N0=100, B0=32, last block covers indices 64-95,
    # but we only have elements 0-99, so indices 96-99 would be invalid
    mask_x = off_x < N0  # Shape: [B0] - True for valid x indices
    mask_y = off_y < N1  # Shape: [B1] - True for valid y indices
    
    # Create 2D mask by broadcasting 1D masks
    # 
    # Broadcasting visualization:
    # mask_y[:, None]: [[True ], [True ], [False]]  Shape: [B1, 1]
    #                  [[True ], [True ], [False]]
    #                  [[False], [False], [False]]
    #
    # mask_x[None, :]: [[True, True, False, False]]  Shape: [1, B0]
    #
    # mask_2d = mask_y[:, None] & mask_x[None, :]:   Shape: [B1, B0]
    # [[True & True,  True & True,  True & False,  True & False ],
    #  [True & True,  True & True,  True & False,  True & False ],
    #  [False & True, False & True, False & False, False & False]]
    # =
    # [[True,  True,  False, False],
    #  [True,  True,  False, False], 
    #  [False, False, False, False]]
    mask_2d = mask_y[:, None] & mask_x[None, :]

    # Load vectors with appropriate masks
    # Only load valid elements, masked elements get filled with 0
    x = tl.load(x_ptr + off_x, mask=mask_x)  # Load x[off_x] where off_x < N0
    y = tl.load(y_ptr + off_y, mask=mask_y)  # Load y[off_y] where off_y < N1

    # Compute outer addition via broadcasting
    # y[:, None]: reshape y to column vector [B1, 1]
    # x[None, :]: reshape x to row vector [1, B0]  
    # Result: z[i,j] = y[i] + x[j] for all valid (i,j)
    z = y[:, None] + x[None, :]

    # Store result with 2D mask to prevent writing to invalid memory locations
    # Only stores z[i,j] where both mask_y[i] and mask_x[j] are True
    tl.store(z_ptr + off_z, z, mask=mask_2d)
    
    return

```
