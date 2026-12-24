import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_clamp_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    block_ptr = X + block_offset
    x = tl.load(block_ptr, mask=block_mask)
    # Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    x_erf = tl.math.erf(x * 0.7071067811865476)
    y = 0.5 * x * (1.0 + x_erf)
    # clamp to [0, 1]
    y = tl.maximum(tl.minimum(y, 1.0), 0.0)
    tl.store(Y + block_offset, y, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_clamp_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
