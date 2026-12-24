import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_relu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    xr = tl.maximum(x, 0.0)
    e = tl.exp(-2.0 * xr)
    num = (1.0 - e) * 2.0
    den = (1.0 + e)
    res = num / den
    tl.store(Y + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _tanh_relu_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
