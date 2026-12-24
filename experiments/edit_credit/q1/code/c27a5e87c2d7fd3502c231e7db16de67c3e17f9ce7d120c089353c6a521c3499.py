import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(X, B, OUT, I, H, W, BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.program_id(2)

    offs = tl.arange(0, BLOCK_SIZE)
    col = j * BLOCK_SIZE + offs  # w index

    for h in range(H):
        base = ((b * I + i) * H + h) * W + j * BLOCK_SIZE
        x = tl.load(X + base + offs)

        # triu over the last two dims: keep where h <= w
        mask = h <= col
        x = tl.where(mask, x, 0.0)

        # GELU exact (nn.GELU default, approx='none'): 0.5*x*(1+erf(x/sqrt(2)))
        SQRT2_INV = 0.7071067811865475
        gelu = 0.5 * x * (1.0 + tl.math.erf(x * SQRT2_INV))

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
        _triu_gelu_bias_kernel[grid](x, self.bias, out, I, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
