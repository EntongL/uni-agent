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
    # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    cdef_sqrt2 = 0.7071067811865476
    xu = x * cdef_sqrt2
    gelu = 0.5 * x * (1.0 + tl.erf(xu))
    # clamp to [0, 1]
    y = tl.maximum(gelu, 0.0)
    y = tl.minimum(y, 1.0)
    Yp = Y + block_offset
    tl.store(Yp, y, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_clamp_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
