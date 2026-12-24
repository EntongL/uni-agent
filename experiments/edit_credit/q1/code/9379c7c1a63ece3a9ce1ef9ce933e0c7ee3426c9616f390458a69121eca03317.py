import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(X, Y, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xv = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    yv = tl.load(Y + offs, mask=mask, other=0.0).to(tl.float32)
    diff = xv - yv
    ssq = tl.sum(tl.where(mask, diff * diff, 0.0))
    dist = tl.sqrt(ssq)
    pi = 3.141592653589793
    s = tl.sin(pi * dist) / (pi * dist)
    tl.store(OUT + pid, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        N = x.numel()
        out = torch.empty((), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _dist_sinc_kernel[grid](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
