import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lor_relu_kernel(X1, X2, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    a = tl.load(X1 + offsets, mask=mask)
    b = tl.load(X2 + offsets, mask=mask)
    pos1 = a > 0
    pos2 = b > 0
    lor = pos1 | pos2
    val = lor.to(tl.float32)
    # relu of a 0/1 float is identity, but keep the op explicit to match reference
    val = tl.maximum(val, tl.zeros_like(val))
    tl.store(OUT + offsets, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x1, x2):
        out = torch.empty_like(x1, dtype=torch.float32)
        n_elements = x1.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _lor_relu_kernel[grid](x1, x2, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
