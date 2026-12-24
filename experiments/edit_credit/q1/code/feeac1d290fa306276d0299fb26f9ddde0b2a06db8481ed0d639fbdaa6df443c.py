import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_rsqrt_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    isneg = tl.where(x == float('-inf'), 1.0, 0.0)
    result = tl.math.rsqrt(isneg + 1e-10)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _isneginf_rsqrt_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
