import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_tanh_sqrt_clamp_kernel(Xp, Op, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(Xp + offs, mask=mask)
    xt = tl.math.tanh(x)
    xt = tl.maximum(xt, 0.0)
    y = tl.sqrt(xt)
    tl.store(Op + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _fused_tanh_sqrt_clamp_kernel[(grid,)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
