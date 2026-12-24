import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_log10_kernel(x_ptr, out_ptr, n_elements, negative_slope, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.where(x > 0, x, x * negative_slope)
    result = tl.log(y.abs() + 1e-6) / tl.log(tl.full([1], 10.0, dtype=tl.float32))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, negative_slope):
        super().__init__()
        self.negative_slope = negative_slope

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _leaky_relu_log10_kernel[grid](
            x, out, n_elements, self.negative_slope, BLOCK=BLOCK
        )
        return out
