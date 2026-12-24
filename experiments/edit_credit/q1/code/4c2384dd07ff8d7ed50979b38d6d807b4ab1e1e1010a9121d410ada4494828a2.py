import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_kernel(X, C, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    c = tl.load(C + offsets, mask=mask)
    res = x + c
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))
        self.constant = nn.Parameter(torch.randn(input_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _add_kernel[grid](x, self.constant, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
