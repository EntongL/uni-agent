import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_softplus_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # torch.round: round half to even
    xr = tl.round(x)
    # Softplus default beta=1, threshold=20
    # if beta*x > threshold: x else (1/beta)*log(1 + exp(beta*x))
    beta = 1.0
    threshold = 20.0
    bx = beta * xr
    big = bx > threshold
    ex = tl.exp(bx)
    soft = (1.0 / beta) * tl.log(1.0 + ex)
    res = tl.where(big, xr, soft)
    tl.store(Y + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _round_softplus_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
