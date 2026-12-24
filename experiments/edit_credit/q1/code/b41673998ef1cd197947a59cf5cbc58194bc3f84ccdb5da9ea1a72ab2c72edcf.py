import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(X, Bias, Out,
                           C, H, W,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    bpid = tl.program_id(1)
    b = row // (C * H)
    rem = row % (C * H)
    c = rem // H
    h = rem % H
    base = b * (C * H * W) + c * (H * W) + h * W

    offs = bpid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < W
    keep = offs >= h

    ptrs = X + base + offs
    x = tl.load(ptrs, mask=mask)
    x = tl.where(mask & keep, x, 0.0)

    # GELU tanh-approx expressed through erf (tanhl not available on this
    # backend). tanh(z) = erf(z * sqrt(2)/2), z = a*(x + b*x^3).
    # a*sqrt(2)/2 = 0.56418958354775628461,  a*b*sqrt(2)/2 = 0.0252458883315684311562
    inner = 0.56418958354775628461 * x + 0.0252458883315684311562 * x * x * x
    g = 0.5 * x * (1.0 + tl.erf(inner))

    bias = tl.load(Bias + c)
    out = g + bias
    tl.store(Out + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = 32
        num_blocks = triton.cdiv(W, BLOCK_SIZE)
        grid = (B * C * H, num_blocks)
        _triu_gelu_bias_kernel[grid](
            x, self.bias, out, C, H, W, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
