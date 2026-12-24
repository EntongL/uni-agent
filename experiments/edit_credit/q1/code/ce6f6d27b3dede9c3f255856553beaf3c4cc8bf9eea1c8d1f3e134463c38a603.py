import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_add_kernel(x_ptr, param_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # GELU (erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
    sqrt2 = tl.sqrt(2.0)
    gelu = 0.5 * x * (1.0 + tl.math.erf(x / sqrt2))
    # param is 1-D of length 128; x is (64,128) row-major, so column index = offs % 128
    col = offs % 128
    p = tl.load(param_ptr + col, mask=mask)
    out = gelu + p
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, bias_shape: tuple):
        super().__init__()
        self.param = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _gelu_add_kernel[grid](x, self.param, out, n_elements, BLOCK=BLOCK)
        return out
