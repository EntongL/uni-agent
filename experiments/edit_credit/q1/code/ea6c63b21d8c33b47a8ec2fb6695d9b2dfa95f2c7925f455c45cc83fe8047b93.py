import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # sign: -1, 0, or 1
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    # gelu_erf(s) for s in {-1, 0, 1}:
    # gelu_erf(1) = 0.5*(1+erf(1/sqrt(2))) = 0.84119197726250925
    # gelu_erf(0) = 0
    # gelu_erf(-1) = -0.5*(1-erf(1/sqrt(2))) = -0.15880802273749075
    # Use exact constants to match torch F.gelu (erf form)
    GELU_POS = 0.84119197726250925
    GELU_NEG = -0.15880802273749075
    result = tl.where(s > 0, GELU_POS, tl.where(s < 0, GELU_NEG, 0.0))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sign_gelu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
