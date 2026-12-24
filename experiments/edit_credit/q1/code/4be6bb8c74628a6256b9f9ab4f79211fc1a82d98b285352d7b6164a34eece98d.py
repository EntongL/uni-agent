import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_ceil_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.ceil(tl.where(tl.isnan(x), 1.0, 0.0).to(tl.float32))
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
        _isnan_ceil_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
