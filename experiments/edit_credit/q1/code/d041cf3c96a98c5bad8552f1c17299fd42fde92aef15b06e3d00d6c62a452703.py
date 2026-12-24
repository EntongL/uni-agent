import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_not_softplus_kernel(Xi, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * BLOCK
    offs = start + tl.arange(0, BLOCK)
    xb = tl.load(Xi + offs)
    yb = 1 - xb
    x = yb.to(tl.float32)
    res = tl.minimum(x, 0.0) + tl.log(1.0 + tl.exp(x))
    tl.store(Out + offs, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n = x.numel()
        BLOCK = 1024
        grid = ((n + BLOCK - 1) // BLOCK,)
        if grid[0] == 0:
            return out
        xi = x.view(torch.int32)
        _logical_not_softplus_kernel[grid](xi, out, n, BLOCK=BLOCK)
        return out
