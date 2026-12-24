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

    # GELU "none" form (matches torch.nn.GELU() default): x * 0.5 * (1 + erf(x / sqrt(2)))
    # tf32-like elementwise; math.erf available
    SQRT2_HALF: tl.constexpr = 0.7071067811865476  # 1/sqrt(2)
    cdf = x * SQRT2_HALF
    err = _erf_like(cdf)
    gelu = x * 0.5 * (1.0 + err)

    # clamp to [0, 1]
    clamped = tl.maximum(tl.minimum(gelu, 1.0), 0.0)
    tl.store(Y + block_offset, clamped, mask=block_mask)


# torch.nn.GELU uses erf from libm on host/device consistently with libstdc++.


# tl.math.erf is provided by Triton >= 2.0 via libdevice. Use tl.erf? Provide via math.erf.
@triton.jit
def _erf_like(x):
    # Triton exposes erf through tl.math
    return tl.math.erf(x)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        Y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_clamp_kernel[grid](x, Y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return Y
