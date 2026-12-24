import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(X, B, OUT, M, N, stride_b, stride_c, stride_cw, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.num_programs(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    b = offs // (M * N)
    r = (offs % (M * N)) // N
    c = offs % N

    x_ptrs = X + b * stride_b + r * stride_c + c * stride_cw
    x = tl.load(x_ptrs)

    # nn.GELU default (erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
    sqrt2: tl.constexpr = 1.4142135623730951
    y = 0.5 * x * (1.0 + tl.erf(x * (0.5 * sqrt2)))

    triu = (r >= c)
    bias = tl.load(B + r)
    res = triu.to(tl.float32) * (y + bias)

    out_ptrs = OUT + b * stride_b + r * stride_c + c * stride_cw
    tl.store(out_ptrs, res)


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
        num_blocks = (B * C * M * N) // BLOCK_SIZE
        if num_blocks == 0:
            num_blocks = 1
        grid = (num_blocks,)

        _triu_gelu_bias_kernel[grid](
            x, b2d, out,
            M, N,
            x.stride(0), x.stride(1), x.stride(3),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
