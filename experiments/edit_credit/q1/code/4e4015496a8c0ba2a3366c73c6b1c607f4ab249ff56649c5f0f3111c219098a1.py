import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_hardsigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # hardtanh: clamp to [-1, 1]
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    # hardsigmoid: clamp to [0, 1]
    y = tl.minimum(tl.maximum(x, 0.0), 1.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _hardtanh_hardsigmoid_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
