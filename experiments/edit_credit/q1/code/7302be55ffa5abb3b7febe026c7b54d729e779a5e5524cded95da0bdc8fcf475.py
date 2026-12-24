import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # acos(x) for x in [0, 1]: seed y ~ pi/2 (error <= ~0.79), refine with Newton on cos.
    y = 1.57079632679489661923
    for _ in tl.range(0, 6):
        c = tl.cos(y)
        s = tl.sin(y)
        y = y - (c - x) / s
    y = tl.maximum(y, 0.0)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _acos_clamp_kernel[grid](x, out, n, BLOCK=block)
        return out
