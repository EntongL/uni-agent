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
    # Reference operator: out = tanh(exp(x)).
    # exp via tl.exp; tanh via the exact identity tanh(v)=(1-e^{-2v})/(1+e^{-2v})
    # with v = exp(x), computed as one reciprocal per element.
    ex = tl.exp(x)
    e2m = tl.exp(-2.0 * ex)
    t = (1.0 - e2m) / (1.0 + e2m)
    tl.store(Y + offs, t, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _exp_tanh_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
