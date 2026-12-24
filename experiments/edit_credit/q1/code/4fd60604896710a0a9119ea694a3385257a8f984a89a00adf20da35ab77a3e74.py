import torch
import triton
import triton.language as tl


@triton.jit
def topk_clip_kernel(
    x_ptr, out_values_ptr, out_indices_ptr,
    n_rows, n_cols, k, min_val, max_val,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr
):
    # Each program handles one row
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float('-inf'))

    # Find top-k indices and values by iterative max
    # We'll do k iterations, each time finding the max and masking it out
    for i in tl.arange(0, BLOCK_K):
        # Find the max value and its index
        max_val_row = tl.max(x, axis=0)
        max_idx = tl.argmax(x, axis=0)
        # Store the value (clipped) and index
        clipped = tl.minimum(tl.maximum(max_val_row, min_val), max_val)
        tl.store(out_values_ptr + row * k + i, clipped)
        tl.store(out_indices_ptr + row * k + i, max_idx)
        # Mask out the max element for next iteration
        x = tl.where(cols == max_idx, float('-inf'), x)


@triton.jit
def topk_clip_full_kernel(
    x_ptr, out_values_ptr, out_indices_ptr,
    n_rows, n_cols, k, min_val, max_val,
    BLOCK_N: tl.constexpr,
):
    # Each program handles one row. Use full sorting approach.
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float('-inf'))

    # Iteratively find top-k
    for i in range(k):
        max_val_row = tl.max(x, axis=0)
        max_idx = tl.argmax(x, axis=0)
        clipped = tl.minimum(tl.maximum(max_val_row, min_val), max_val)
        tl.store(out_values_ptr + row * k + i, clipped)
        tl.store(out_indices_ptr + row * k + i, max_idx)
        x = tl.where(cols == max_idx, float('-inf'), x)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super(ModelNew, self).__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        x_shape = x.shape
        # Flatten to 2D: (rows, cols)
        # topk operates along last dim
        if x.dim() == 1:
            x_2d = x.unsqueeze(0)
            n_rows = 1
            n_cols = x_shape[0]
        else:
            # Flatten leading dims into rows
            x_2d = x.reshape(-1, x_shape[-1])
            n_rows = x_2d.shape[0]
            n_cols = x_shape[-1]

        out_values = torch.empty(n_rows, self.k, device=x.device, dtype=x.dtype)
        out_indices = torch.empty(n_rows, self.k, device=x.device, dtype=torch.int64)

        # Choose block size
        BLOCK_N = triton.next_power_of_2(n_cols)

        grid = (n_rows,)
        topk_clip_full_kernel[grid](
            x_2d, out_values, out_indices,
            n_rows, n_cols, self.k, self.min_val, self.max_val,
            BLOCK_N=BLOCK_N,
        )

        # Reshape outputs back
        if x.dim() == 1:
            return out_values.reshape(-1), out_indices.reshape(-1)
        else:
            # topk returns same shape as input for values, with last dim = k
            out_shape = list(x_shape[:-1]) + [self.k]
            return out_values.reshape(out_shape), out_indices.reshape(out_shape)
