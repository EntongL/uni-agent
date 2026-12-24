import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_relu_kernel(X1, X2, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    a = tl.load(X1 + offsets, mask=mask)
    b = tl.load(X2 + offsets, mask=mask)
    r = ((a > 0) | (b > 0)).to(tl.float32)
    # relu of a 0/1 float is itself
    r = tl.maximum(r, 0.0)
    tl.store(OUT + offsets, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x1, x2):
        out = torch.empty_like(x1)
        n_elements = x1.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _logical_or_relu_kernel[grid](x1, x2, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
