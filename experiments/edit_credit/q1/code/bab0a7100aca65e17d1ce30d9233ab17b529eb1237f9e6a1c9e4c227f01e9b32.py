import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_max_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float('-inf'))
    y = tl.log(x + 1)
    m = tl.max(y)
    tl.store(Out, m)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty((), dtype=x.dtype, device=x.device)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _log1p_max_kernel[grid](x, out, n, BLOCK=block)
        return out
