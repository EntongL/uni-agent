import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_pow_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    # Elementwise operator: Y = gelu(x^2)  with v = x^2.
    # GELU (exact erf form): 0.5 * v * (1 + erf(v / sqrt(2))).
    # fp32 core (accurate to ~1e-7) then rounded to fp16 to match the
    # framework's fp16 golden path.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    v = x * x
    u = v * 0.70710678118654752440  # v / sqrt(2)
    erf_val = tl.math.erf(u)
    y = 0.5 * v * (1.0 + erf_val)
    y = tl.cast(y, tl.float16)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _gelu_pow_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return []
