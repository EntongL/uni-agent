import torch
import triton
import triton.language as tl


@triton.jit
def _relu_eq_kernel(X, Y, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xv = tl.load(X + offs, mask=mask)
    yv = tl.load(Y + offs, mask=mask)
    xr = tl.maximum(xv, 0.0)
    res = (xr == yv)
    tl.store(Out + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty_like(y)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _relu_eq_kernel[grid](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
