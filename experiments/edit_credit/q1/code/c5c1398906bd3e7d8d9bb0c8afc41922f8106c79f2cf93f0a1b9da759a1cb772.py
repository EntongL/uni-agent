import torch
import triton
import triton.language as tl


@triton.jit
def _amax_roll_cat_kernel(x_ptr, out_ptr, N, SHIFT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N

    # max of the row -> output column 0
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    m = tl.max(vals, axis=0)
    tl.store(out_ptr + row * (N + 1), m)

    # rolled part: out[row, 1 + j] = x[row, (j - SHIFT) mod N]
    # = x[row, j - SHIFT] if j >= SHIFT else x[row, j - SHIFT + N]
    j = cols
    src_hi = j - SHIFT
    src_lo = j - SHIFT + N
    val_hi = tl.load(x_ptr + row * N + src_hi, mask=mask & (j >= SHIFT), other=0.0)
    val_lo = tl.load(x_ptr + row * N + src_lo, mask=mask & (j < SHIFT), other=0.0)
    val = tl.where(j >= SHIFT, val_hi, val_lo)
    tl.store(out_ptr + row * (N + 1) + 1 + j, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        R, N = x.shape
        out = torch.empty((R, N + 1), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(N)
        _amax_roll_cat_kernel[(R,)](x, out, N, SHIFT=2, BLOCK=BLOCK)
        return out
