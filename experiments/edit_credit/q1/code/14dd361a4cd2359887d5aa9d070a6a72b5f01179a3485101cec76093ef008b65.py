import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(X, B, OUT, MN, N, SB, SC, SCW, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.num_programs(0)
    offs64 = (pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)) * tl.full(1, 1, tl.int64)
    mask = offs64 < total

    b = offs64 // MN
    r = (offs64 % MN) // N
    c = offs64 % N

    x_ptrs = X + b * SB + r * SC + c * SCW
    x = tl.load(x_ptrs, mask=mask, other=0.0)

    # nn.GELU default (erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
    sqrt2: tl.constexpr = 1.4142135623730951
    y = 0.5 * x * (1.0 + tl.erf(x * (0.5 * sqrt2)))

    triu = (r >= c)
    bias = tl.load(B + r, mask=mask, other=0.0)
    res = triu.to(tl.float32) * (y + bias)

    out_ptrs = OUT + b * SB + r * SC + c * SCW
    tl.store(out_ptrs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.input_size = input_size
        self.bias_shape = tuple(bias_shape)

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        M = self.input_size
        N = W

        b2d = self.bias.reshape(M)

        BLOCK_SIZE = 128
        num_blocks = (B * C * M * N + BLOCK_SIZE - 1) // BLOCK_SIZE
        grid = (num_blocks,)

        def t(v):
            return torch.tensor(v, dtype=torch.int64)

        _triu_gelu_bias_kernel[grid](
            x, b2d, out,
            M * N, N,
            t(x.stride(0)), t(x.stride(1)), t(x.stride(3)),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
