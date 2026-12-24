import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_pow2_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    x2 = x * x
    # GELU tanh approximation: 0.5*x2*(1 + tanh(sqrt(2/pi)*(z + 0.044715*z^3)))
    k = 0.7978845608028654
    c = 0.044715
    inner = k * (x2 + c * x2 * x2 * x2)
    y = 0.5 * x2 * (1.0 + tl.tanh(inner))
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _gelu_pow2_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
