import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_relu_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # acos(x) = pi/2 - asin(x); asin(x) = ln(x + sqrt(1 - x^2))
    # relu(acos(x)) = 0 for x < 0, else pi/2 - ln(x + sqrt(1 - x^2))
    one_minus_x2 = tl.maximum(1.0 - x * x, 0.0)
    s = tl.sqrt(one_minus_x2)
    log_term = tl.log(x + s)
    acos_val = 1.5707963267948966 - log_term
    y = tl.where(x < 0.0, 0.0, acos_val)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 128
        grid = ((N + BLOCK - 1) // BLOCK,)
        _acos_relu_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
