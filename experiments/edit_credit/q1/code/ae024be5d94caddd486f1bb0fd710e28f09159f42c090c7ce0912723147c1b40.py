import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_tan_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    e = tl.exp(x) - 1.0
    out = tl.sin(e) / tl.cos(e)
    tl.store(Out + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = ((n + BLOCK - 1) // BLOCK,)
        _expm1_tan_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
