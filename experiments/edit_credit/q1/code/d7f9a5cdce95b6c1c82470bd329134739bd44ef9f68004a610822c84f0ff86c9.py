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
    c1 = a > 0
    c2 = b > 0
    lor = c1 | c2
    # relu of a 0/1 bool-cast float is identity; keep values exactly 0.0/1.0.
    out = tl.maximum(lor.to(tl.float32), tl.zeros_like(lor.to(tl.float32)))
    tl.store(OUT + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        out = torch.empty_like(x1, dtype=torch.float32)
        n_elements = out.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _logical_or_relu_kernel[grid](x1, x2, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
