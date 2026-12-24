import torch
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # near-IEEE log1p from log2/exp2/fma, then report the raw int32 cast (truncation).
    s = x + 1.0
    l = tl.log2(s)
    t = l - (l.to(tl.int32).to(tl.float32))
    e = tl.exp2(t)
    c = 1.4426950408889634
    log1p = tl.fma(c, l, tl.fma(-c, e - 1.0, t))
    r = log1p.to(tl.int32).to(tl.float32)
    tl.store(Y + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _probe_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
