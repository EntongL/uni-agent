import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_relu_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    isnan = tl.math.isnan(x)
    result = tl.where(isnan, 1.0, 0.0).to(tl.float32)
    result = tl.maximum(result, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _isnan_relu_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
