import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_tanh_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
    e2 = tl.exp(2.0 * x)
    t = (e2 - 1.0) / (e2 + 1.0)
    # sigmoid(t) = 1 / (1 + exp(-t))
    et = tl.exp(-t)
    s = 1.0 / (1.0 + et)
    tl.store(OUT + offs, s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_tanh_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
