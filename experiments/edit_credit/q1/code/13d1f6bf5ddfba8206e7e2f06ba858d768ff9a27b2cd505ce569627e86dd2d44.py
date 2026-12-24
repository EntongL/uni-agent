import torch
import triton
import triton.language as tl


@triton.jit
def _acos_maximum_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    s = tl.sqrt(tl.maximum(1.0 - x * x, 0.0))
    y = tl.maximum(tl.atan2(s, x), 0.0)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _acos_maximum_kernel[grid](x, out, n, BLOCK=block)
        return out
