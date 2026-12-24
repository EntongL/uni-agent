import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_tan_kernel(X, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    e = tl.exp(x) - 1.0
    t = tl.exp(2.0 * x) - 1.0
    d = tl.exp(2.0 * x) + 1.0
    y = e * t / d
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n = x.numel()
        block = 256
        grid = (triton.cdiv(n, block),)
        _expm1_tan_kernel[grid](x, y, n, BLOCK=block)
        return y
