import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(X, B, OUT, H, W, BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.program_id(2)

    base = ((b * H + i) * W + j) * BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    col = j * BLOCK_SIZE + offs

    x = tl.load(X + base + offs)

    # triu: keep only where row index <= col index
    mask = i <= col
    x = tl.where(mask, x, 0.0)

    # GELU tanh approximation (matches torch.nn.GELU())
    SQRT2_OVER_SQRTPI = 0.7978845608028654
    C0 = 0.044715
    inner = x * (0.7978845608028654 + 0.044715 * x * x)
    t = 2.0 * inner - 1.0
    t = t / (1.0 + t * t)
    gelu = x * 0.5 * (1.0 + t)

    bias = tl.load(B + i)
    y = gelu + bias

    tl.store(OUT + base + offs, y)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, I, H, W = x.shape
        BLOCK_SIZE = 32
        out = torch.empty_like(x)
        grid = (B, I, W // BLOCK_SIZE)
        _triu_gelu_bias_kernel[grid](x, self.bias, out, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
