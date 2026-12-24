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
    # Exact GELU(x^2) in double precision to minimize numerical error:
    # GELU(z) = 0.5 * z * (1 + erf(z / sqrt(2)))
    z = x2.to(tl.float64)
    e = tl.erf(z / 1.4142135623730951)
    y = 0.5 * z * (1.0 + e)
    tl.store(out_ptr + offs, y.to(tl.float32), mask=mask)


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
