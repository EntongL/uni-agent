import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(X, B, OUT,
                           M, N,
                           stride_b, stride_c, stride_r, stride_cw,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_bc = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x_ptrs = X + pid_bc * stride_b + offs_m[:, None] * stride_c + offs_n[None, :] * stride_cw
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N) & (offs_m[:, None] >= offs_n[None, :])
    x = tl.load(x_ptrs, mask=mask, other=0.0)

    # GELU (tanh approximation), matching nn.GELU default
    sqrt2_over_pi: tl.constexpr = 0.7978845608028654
    three_over_eight: tl.constexpr = 0.375
    g = x * 0.5 * (1.0 + tl.math.tanh(sqrt2_over_pi * (x + three_over_eight * x * x * x)))

    b_ptrs = B + offs_m * M
    bias = tl.load(b_ptrs, mask=offs_m < M, other=0.0)

    out = g + bias[:, None]

    out_ptrs = OUT + pid_bc * stride_b + offs_m[:, None] * stride_c + offs_n[None, :] * stride_cw
    tl.store(out_ptrs, out, mask=mask)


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

        def grid(meta):
            return (triton.cdiv(M, meta["BLOCK_M"]),
                    triton.cdiv(N, meta["BLOCK_N"]),
                    B * C)

        _triu_gelu_bias_kernel[(grid,)](
            x, b2d, out,
            M, N,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            BLOCK_M=32, BLOCK_N=32,
        )
        return out
