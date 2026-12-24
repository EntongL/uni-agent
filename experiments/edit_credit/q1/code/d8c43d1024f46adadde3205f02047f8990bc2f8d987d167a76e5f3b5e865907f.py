import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(X, B, OUT,
                           SB, SC, SH, SW,
                           M, N,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_bc = tl.program_id(2)

    # keep every offset / stride computation in 64-bit to avoid int32 overflow
    pid_bc64 = pid_bc.to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_m64 = offs_m.to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_n64 = offs_n.to(tl.int64)

    # row-major contiguous index: bc * SB + m * SC + h * SH + n * SW
    base = (pid_bc64 * SB + offs_m64[:, None] * SC + offs_n64[None, :] * SW)

    # mask: valid row / valid col, plus the upper-triangular (h >= n) restriction
    valid = (offs_m64[:, None] < M) & (offs_n64[None, :] < N) & (offs_m64[:, None] >= offs_n64[None, :])

    x_ptrs = (X + base).to(tl.pointer_type(tl.float32))
    x = tl.load(x_ptrs, mask=valid, other=0.0)

    # nn.GELU default (erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
    y = 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865475))

    # bias broadcast over M (input_size); m index maps 1:1 to the C/H rows
    b = tl.load(B + offs_m, mask=offs_m < M, other=0.0)

    res = (y + b[:, None]) * valid.to(tl.float32)

    out_ptrs = (OUT + base).to(tl.pointer_type(tl.float32))
    tl.store(out_ptrs, res, mask=valid)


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

        BM = 32
        BN = 32

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B * C)

        _triu_gelu_bias_kernel[grid](
            x, b2d, out,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            M, N,
            BLOCK_M=BM, BLOCK_N=BN,
        )
        return out
