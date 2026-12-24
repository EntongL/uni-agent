import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(x_ptr, out_ptr, num_rows, num_cols, BLOCK: tl.constexpr):
    # Each program handles one row of the output (num_cols x num_cols).
    row = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK)
    # Load the full row of x (length num_cols)
    x_row = tl.load(x_ptr + row * num_cols + col_offsets)
    # Softmax over the row
    x_max = tl.max(x_row)
    exp = tl.exp(x_row - x_max)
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
        # x shape: (16, 32, 64); sum over dim=2 -> (16, 32)
        x = torch.sum(x, dim=self.num_dims)
        num_rows, num_cols = x.shape[0], x.shape[1]
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(num_cols)
        grid = (num_rows,)
        _sum_softmax_tril_kernel[grid](x, out, num_rows, num_cols, BLOCK=BLOCK)
        return out
