import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_silu_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    x = tl.log2(x)
    # silu(x) = x * sigmoid(x) = x / (1 + exp(-x))
    sigmoid_x = tl.sigmoid(x)
    y = x * sigmoid_x
    tl.store(OUT + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log2_silu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
