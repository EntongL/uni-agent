import torch
import triton
import triton.language as tl


@triton.jit
def _acos_maximum_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    # acos(x) = 2 * asin(sqrt((1 - x) / 2))
    inner = tl.sqrt(tl.maximum((1.0 - x) * 0.5, 0.0))
    y = tl.maximum(2.0 * tl.asin(inner), 0.0)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _acos_maximum_kernel[grid](x, out, n, BLOCK=block)
        return out
