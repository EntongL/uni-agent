import torch
import triton
import triton.language as tl


@triton.jit
def _amax_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    m = tl.max(vals, axis=0)
    tl.store(out_ptr + row * (N + 1), m)


@triton.jit
def _roll_kernel(x_ptr, out_ptr, N, SHIFT: tl.constexpr, BLOCK: tl.constexpr):
    # out[row, 1 + j] = x[row, (j - SHIFT) mod N]  for j in 0..N-1
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    mask = j < N
    src_hi = j - SHIFT          # valid where j >= SHIFT
    src_lo = j - SHIFT + N      # valid where j < SHIFT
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
        _amax_kernel[(R,)](x, out, N, BLOCK=BLOCK)
        _roll_kernel[(R,)](x, out, N, SHIFT=2, BLOCK=BLOCK)
        return out
