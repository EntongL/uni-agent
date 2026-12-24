import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mul_kernel(X_IN, W_SCALAR, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_IN + offsets, mask=mask)
    w_val = tl.load(W_SCALAR)
    res = tl.maximum(x, 0.0) * w_val
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, weight):
        x_shape = x.shape
        x_flat = x.contiguous().view(-1)
        n_elements = x_flat.numel()
        out = torch.empty_like(x_flat)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu_mul_kernel[grid](x_flat, weight, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x_shape)
