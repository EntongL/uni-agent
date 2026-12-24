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
    # gelu tanh approx: 0.5 * s * (1 + tanh(sqrt(2/pi) * (s + 0.044715 * s^3)))
    # since s in {-1,0,1}, s^3 = s, so inner = s * (1 + 0.044715)
    # = 0.5 * s * (1 + tanh(0.7978845608028654 * s * 1.044715))
    c = 0.7978845608028654 * 1.044715
    inner = tl.math.tanh(c * s)
    result = 0.5 * s * (1.0 + inner)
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
