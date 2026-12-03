"""One program per row. Three blocked passes: max, sum of exp, write."""
import torch
import triton
import triton.language as tl

BLOCK = 1024


@triton.jit
def kernel(x_ptr, y_ptr, N, nblocks, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_row = x_ptr + row * N
    y_row = y_ptr + row * N
    peak = -1.0e30
    for blk in range(nblocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs, mask=mask, other=-1.0e30).to(tl.float32)
        peak = tl.maximum(peak, tl.max(x, axis=0))
    total = 0.0
    for blk in range(nblocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs, mask=mask, other=-1.0e30).to(tl.float32)
        total += tl.sum(tl.where(mask, tl.exp(x - peak), 0.0), axis=0)
    for blk in range(nblocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_row + offs, mask=mask, other=-1.0e30).to(tl.float32)
        y = (tl.exp(x - peak) / total).to(tl.float16)
        tl.store(y_row + offs, y, mask=mask)


def run(x, y):
    m, n = x.shape
    kernel[(m,)](x, y, n, triton.cdiv(n, BLOCK), BLOCK=BLOCK)


class ModelNew(torch.nn.Module):
    def forward(self, x):
        y = torch.empty_like(x)
        run(x, y)
        return y
