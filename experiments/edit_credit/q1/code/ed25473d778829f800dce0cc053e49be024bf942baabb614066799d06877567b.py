import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_silu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask, other=1.0)
    # z = log2(x)
    z = tl.log2(x)
    # silu(z) = z * sigmoid(z); compute sigmoid manually to avoid tl.sigmoid lowering issues
    # sigmoid(z) = 1 / (1 + exp(-z))
    sig = 1.0 / (1.0 + tl.exp(-z))
    y = z * sig
    tl.store(Y + block_offset, y, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 32
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log2_silu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
