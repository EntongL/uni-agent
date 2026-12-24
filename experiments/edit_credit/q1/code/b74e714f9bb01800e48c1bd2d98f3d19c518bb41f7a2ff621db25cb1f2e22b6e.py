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
    # erf(x) = 2/sqrt(pi) * (x + x^3/3 + x^5/10 + x^7/42 + x^9/216)
    inv_sqrt_pi = 2.0 / 1.7724538509055158963
    s = x2 + x2 * (x2 * (1.0 / 3.0 + x2 * (1.0 / 10.0 + x2 * (1.0 / 42.0 + x2 * (1.0 / 216.0)))))
    erf = inv_sqrt_pi * s
    y = 0.5 * x2 * (1.0 + erf)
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
