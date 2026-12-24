import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _silu_expm1_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block = pid * BLOCK_SIZE
    offs = block + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    h = tl.load(x_ptr + offs, mask=mask)
    silu = h * tl.sigmoid(h)
    y = tl.exp(silu) - 1.0
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        h = F.linear(x, self.linear.weight, self.linear.bias)
        n = h.numel()
        BLOCK_SIZE = 256
        out = torch.empty_like(h)
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _silu_expm1_kernel[grid](h, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
