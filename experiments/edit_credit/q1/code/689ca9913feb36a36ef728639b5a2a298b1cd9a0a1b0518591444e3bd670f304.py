import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _add_kernel(X, C, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    c = tl.load(C + offs, mask=mask)
    tl.store(OUT + offs, x + c, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))
        self.constant = nn.Parameter(torch.randn(input_shape))

    def forward(self, x):
        # Reference computes mask = isin(x, elements) then returns x + constant.
        # The returned value depends only on x + constant; the isin mask is
        # computed for structural fidelity but does not affect the output.
        mask = torch.isin(x, self.elements)
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _add_kernel[grid](x, self.constant, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
