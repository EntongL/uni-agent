import torch
import triton
import triton.language as tl


@triton.jit
def _cos_cumsum_dim0_kernel(X, Y, R, C, BLOCK_SIZE: tl.constexpr):
    # Each program handles one column (index = tl.program_id(0)).
    # X layout: [R, C] row-major. X[i, c] at offset i*C + c.
    c = tl.program_id(0)
    # running carry across tiles
    carry = tl.zeros((), dtype=X.dtype.element_ty)
    r0 = 0
    while r0 < R:
        rows = r0 + tl.arange(0, BLOCK_SIZE)
        mask = rows < R
        offs = rows * C + c
        x = tl.load(X + offs, mask=mask)
        xv = tl.cos(x)
        # within-tile inclusive cumsum
        inc = tl.cumsum(xv)
        out = inc + carry
        tl.store(Y + offs, out, mask=mask)
        # update carry with sum of this tile's elements
        # masked sum: zero out masked lanes
        xv_m = tl.where(mask, xv, 0.0)
        carry += tl.sum(xv_m)
        r0 += BLOCK_SIZE


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (C,)
        _cos_cumsum_dim0_kernel[grid](x, y, R, C, BLOCK_SIZE=BLOCK_SIZE)
        return y
