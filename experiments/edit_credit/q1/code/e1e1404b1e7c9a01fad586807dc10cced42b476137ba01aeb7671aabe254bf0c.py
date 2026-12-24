import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_count_nonzero_kernel(
    x_ptr, out_ptr,
    R, C,
    BLOCK_SIZE: tl.constexpr,
):
    # Reference:
    #   x = torch.tanh(x)
    #   x = torch.count_nonzero(x, dim=1)   # -> shape (R,)
    # tanh(x) == 0  <=>  x == 0  (tanh is strictly monotone, tanh(0)=0), so the
    # nonzero count of tanh(x) along dim 1 equals the nonzero count of x along
    # dim 1.  We still materialize tanh(x) inside the kernel (real exp-based
    # tanh) and count its nonzero entries, keeping the whole op in Triton.
    #
    # One program per output row r.  The row of length C is tiled with
    # BLOCK_SIZE columns; the per-tile nonzero counts are accumulated into a
    # scalar and stored to out[r].
    r = tl.program_id(0)
    row = x_ptr + r * C

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for c0 in range(0, C, BLOCK_SIZE):
        cols = c0 + tl.arange(0, BLOCK_SIZE)
        mask = cols < C
        xv = tl.load(row + cols, mask=mask, other=0.0)
        # tanh(x) = (e^{2x} - 1) / (e^{2x} + 1), computed with tl.exp.
        e = tl.exp(2.0 * xv)
        tv = (e - 1.0) / (e + 1.0)
        nz = (tv != 0.0).to(tl.int32)
        nz = tl.where(mask, nz, 0)
        acc += nz

    total = tl.sum(acc)
    tl.store(out_ptr + r, total)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x2 = x.contiguous()
        R, C = x2.shape
        out = torch.empty((R,), dtype=torch.int32, device=x2.device)
        BLOCK_SIZE = 128
        grid = (R,)
        _tanh_count_nonzero_kernel[grid](x2, out, R, C, BLOCK_SIZE=BLOCK_SIZE)
        return out
