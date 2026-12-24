import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_tanh_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)

    # e = exp(x)
    e = tl.exp(x)

    # tanh(e) computed in a stable, torch-matching way.
    # tanh(t) = 1 - 2 / (exp(2t) + 1) for t >= 0
    # tanh(t) = -1 + 2 / (exp(-2t) + 1) for t < 0
    pos = e >= 0.0
    e2 = tl.where(pos, 2.0 * e, -2.0 * e)
    ep2 = tl.exp(e2)
    tanh_pos = 1.0 - 2.0 / (ep2 + 1.0)
    tanh_neg = -1.0 + 2.0 / (ep2 + 1.0)
    y = tl.where(pos, tanh_pos, tanh_neg)

    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        xc = x.contiguous()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _exp_tanh_kernel[grid](xc, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
