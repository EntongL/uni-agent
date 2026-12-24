import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_softplus_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offs = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_offs < n_elements
    x = tl.load(X + block_offs, mask=mask)
    # softplus(x) = log(1 + exp(x)); numerically stable form:
    #   x > 0  -> x + log1p(exp(-x))
    #   else   -> log1p(exp(x))
    pos = x > 0
    soft = tl.where(pos, x + tl.log1p(tl.exp(-x)), tl.log1p(tl.exp(x)))
    y = tl.sin(soft)
    tl.store(Y + block_offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        # number of programs needed to cover n_elements
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sin_softplus_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
