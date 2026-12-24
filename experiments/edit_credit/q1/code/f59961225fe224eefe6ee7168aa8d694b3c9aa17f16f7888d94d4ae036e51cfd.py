import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_clamp_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # exact GELU: x * 0.5 * (1 + erf(x / sqrt(2)))
    y = 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865475244))
    # clamp to [0, 1]
    y = tl.maximum(y, 0.0)
    y = tl.minimum(y, 1.0)
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_clamp_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
