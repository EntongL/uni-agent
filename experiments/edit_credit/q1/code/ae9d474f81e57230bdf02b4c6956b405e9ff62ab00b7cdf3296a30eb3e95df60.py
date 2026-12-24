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
    # sign: +1 if x>0, -1 if x<0, 0 if x==0
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    # gelu(sign(x)): since s in {-1, 0, 1}, gelu values are constants
    # gelu(1) = 0.5 * (1 + erf(1/sqrt(2))) ~= 0.8413447460685429
    # gelu(0) = 0
    # gelu(-1) = -0.5 * (1 - erf(1/sqrt(2))) ~= -0.15865525393145714
    # result = s * gelu(1) for s=1, s * gelu(-1)/(-1) for s=-1
    # Simplify: result = 0.5 * s * (1 + erf(s/sqrt(2)))
    # For s=1: 0.5*(1+erf(0.7071)) = 0.84134...
    # For s=-1: 0.5*(-1)*(1+erf(-0.7071)) = 0.5*(-1)*(1-0.6827) = -0.15866...
    # For s=0: 0
    # Use: result = s * 0.5 * (1 + s * 0.6826894946310213)
    # which gives: s=1 -> 0.5*1.6827=0.8413, s=-1 -> -0.5*0.3173=-0.1586, s=0 -> 0
    result = s * 0.5 * (1.0 + s * 0.6826894946310213)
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
