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
    p = tl.load(param_ptr + offs, mask=mask)
    y = x + p
    # GELU (erf form), computed in the tensor's native dtype to match golden rounding
    gelu = 0.5 * y * (1.0 + tl.math.erf(y * 0.7071067811865476))
    tl.store(out_ptr + offs, gelu.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, parameter_shape):
        super().__init__()
        self.parameter = nn.Parameter(torch.randn(*parameter_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _gelu_add_kernel[grid](x, self.parameter, out, n_elements, BLOCK=BLOCK)
        return out
