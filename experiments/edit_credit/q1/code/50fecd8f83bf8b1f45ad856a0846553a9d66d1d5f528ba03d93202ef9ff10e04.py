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
    # GELU(x^2), default (erf) form: 0.5 * z * (1 + erf(z / sqrt(2)))
    y = 0.5 * x2 * (1.0 + tl.erf(x2 / 1.4142135623730951))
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
