import torch
import triton
import triton.language as tl


@triton.jit
def _amax_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=float("-inf"))
    m = tl.max(vals, axis=0)
    tl.store(out_ptr + row, m)


@triton.jit
def _roll_cat_kernel(x_ptr, max_ptr, out_ptr, N,
                     shift: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    # source column in x: (col - shift) % N  (roll forward by shift)
    src = (cols - shift) % N
    vals = tl.load(x_ptr + row * N + src, mask=mask, other=0.0)
    # out column 0 = amax, columns 1.. = rolled
    out_col = cols + 1
    omask = cols < (N - 1)
    tl.store(out_ptr + row * (N + 1) + out_col, vals, mask=omask)
    m = tl.load(max_ptr + row)
    tl.store(out_ptr + row * (N + 1), m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N + 1), dtype=x.dtype, device=x.device)
        max_val = torch.empty((M,), dtype=x.dtype, device=x.device)

        BLOCK = triton.next_power_of_2(N)
        _amax_kernel[(M,)](x, max_val, N, BLOCK=BLOCK, num_warps=4)
        _roll_cat_kernel[(M,)](x, max_val, out, N, shift=2, BLOCK=BLOCK,
                               num_warps=4)
        return out
