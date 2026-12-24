import torch
import triton
import triton.language as tl


@triton.jit
def _relu_eq_kernel(X, Y, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    xr = tl.maximum(x, 0.0)
    res = (xr == y)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty_like(y)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _relu_eq_kernel[grid](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
