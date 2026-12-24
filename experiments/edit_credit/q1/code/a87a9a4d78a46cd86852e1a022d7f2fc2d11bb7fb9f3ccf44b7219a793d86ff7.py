import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_relu_kernel(X1, X2, OUT, n_elem, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elem
    a = tl.load(X1 + offsets, mask=mask)
    b = tl.load(X2 + offsets, mask=mask)
    pos_a = a > 0
    pos_b = b > 0
    lor = tl.logical_or(pos_a, pos_b)
    val = lor.to(tl.float32)          # relu of {0,1} float == itself
    tl.store(OUT + offsets, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x1, x2):
        out = torch.empty_like(x1, dtype=torch.float32)
        n_elem = out.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _logical_or_relu_kernel[grid](x1, x2, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
