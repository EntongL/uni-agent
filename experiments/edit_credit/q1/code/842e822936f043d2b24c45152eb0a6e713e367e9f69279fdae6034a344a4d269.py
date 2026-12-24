import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    r = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    # min(r, 1.0) * 0.5 * 2.0 == min(r, 1.0)
    out = tl.minimum(r, 1.0)
    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, expansion_factor):
        super().__init__()
        self.input_size = input_size
        self.expansion_factor = expansion_factor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _softplus_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
