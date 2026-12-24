import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tanh_kernel(Xp, Op, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(Xp + offs, mask=mask)
    # relu
    xr = tl.maximum(x, 0.0)
    # tanh via exp formulation for numerically stable positive domain
    # tanh(t) = (e^{2t} - 1) / (e^{2t} + 1)
    e2 = tl.exp(2.0 * xr)
    y = (e2 - 1.0) / (e2 + 1.0)
    tl.store(Op + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        # choose grid covering all elements; cap to avoid huge grids
        grid_size = triton.cdiv(n_elements, BLOCK_SIZE)
        if grid_size < 1:
            grid_size = 1
        _relu_tanh_kernel[(grid_size,)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
