import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(x_ptr, out_ptr, num_rows, num_cols, depth, BLOCK: tl.constexpr):
    # Each program handles one row of the output (num_cols x num_cols).
    # x has shape (num_rows, num_cols, depth).
    # Step 1: sum over depth -> (num_rows, num_cols)
    # Step 2: softmax over the last dim (num_cols)
    # Step 3: tril
    row = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK)
    # Sum over depth dimension
    acc = tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty)
    for d in range(0, depth):
        acc += tl.load(x_ptr + (row * num_cols + col_offsets) * depth + d)
    # Softmax over the row
    x_max = tl.max(acc)
    exp = tl.exp(acc - x_max)
    denom = tl.sum(exp)
    softmax = exp / denom
    # Tril: keep where col <= row
    mask = col_offsets <= row
    result = tl.where(mask, softmax, 0.0)
    tl.store(out_ptr + row * num_cols + col_offsets, result)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        num_rows, num_cols, depth = x.shape
        out = torch.empty((num_rows, num_cols), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(num_cols)
        grid = (num_rows,)
        _sum_softmax_tril_kernel[grid](x, out, num_rows, num_cols, depth, BLOCK=BLOCK)
        return out
