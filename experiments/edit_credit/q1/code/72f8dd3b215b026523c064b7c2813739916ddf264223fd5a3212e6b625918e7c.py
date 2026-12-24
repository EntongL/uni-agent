import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, values_shape):
        super().__init__()
        self.gelu = nn.GELU()
        self.values = nn.Parameter(torch.randn(values_shape))

    def forward(self, x):
        mask = torch.isin(x, self.values)
        x = x[mask]
        out = torch.empty_like(x)
        n = x.numel()
        if n > 0:
            BLOCK = 1024
            grid = (triton.cdiv(n, BLOCK),)
            _gelu_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
