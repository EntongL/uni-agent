import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_add_kernel(X, Param, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    p = tl.load(Param)
    y = x + p
    y = tl.maximum(tl.minimum(y, 1.0), -1.0)
    tl.store(OUT + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, param_value):
        super().__init__()
        self.param = nn.Parameter(torch.tensor(param_value))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _hardtanh_add_kernel[grid](x, self.param, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
