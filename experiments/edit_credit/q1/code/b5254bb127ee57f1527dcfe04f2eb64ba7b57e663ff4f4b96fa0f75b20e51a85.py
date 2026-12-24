import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_floor_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X + offsets, mask=mask)

    # softplus(x) = log(1 + exp(x)); numerically stable form
    # x - logaddexp(0, x) ... equivalently logaddexp(0, x)
    sp = tl.math.logaddexp(0.0, x)

    floored = tl.floor(sp)

    tl.store(OUT + offsets, floored, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()

        BLOCK_SIZE = 1024
        # fixed grid, launch programs covering all elements
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        _softplus_floor_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        return out
