import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_hardswish_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # erf approximation
    y = tl.math.erf(x)
    # hardswish: x * relu6(x + 3) / 6
    result = y * tl.maximum(tl.minimum(y + 3.0, 6.0), 0.0) / 6.0
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _erf_hardswish_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
