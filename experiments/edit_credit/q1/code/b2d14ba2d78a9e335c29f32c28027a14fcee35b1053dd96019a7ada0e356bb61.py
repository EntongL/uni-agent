import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_sin_kernel(x_ptr, o_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)

    # softplus with beta=1.0, threshold=20.0: sp = x where x >= threshold else log1p(exp(x))
    # Use numerically-stable form to avoid overflow on large positive x.
    # log1p(exp(x)) = where(x > 0, x + log1p(exp(-x)), log1p(exp(x)))
    xpos = tl.where(x > 0.0, x + tl.log(1.0 + tl.exp(-x)), tl.log(1.0 + tl.exp(x)))
    sp = tl.where(x >= 20.0, x, xpos)
    res = tl.sin(sp)
    tl.store(o_ptr + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        x_contig = x.contiguous()
        o_contig = out.view(-1)
        n_elements = o_contig.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_sin_kernel[grid](x_contig, o_contig, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(128, 512)]


def get_init_inputs():
    return []
