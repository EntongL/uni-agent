import torch
import triton
import triton.language as tl


@triton.jit
def _amax_roll_cat_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    # Load the full row once (used for both the max and the rolled values).
    x_row = tl.load(x_ptr + row * N + cols, mask=mask, other=float("-inf"))

    # Column 0 holds the row-wise maximum.
    row_max = tl.max(x_row, axis=0)
    tl.store(out_ptr + row * (N + 1), row_max)

    # Columns 1..N hold roll(x, shifts=2, dims=1):
    #   result[row, 1 + c] = x[row, (c - 2) mod N]
    src = (cols - 2) % N
    rolled = tl.load(x_ptr + row * N + src, mask=mask, other=0.0)
    tl.store(out_ptr + row * (N + 1) + cols + 1, rolled, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N + 1), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _amax_roll_cat_kernel[(M,)](x, out, N, BLOCK_N=BLOCK_N, num_warps=4)
        return out
