import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bias_relu_kernel(X, B, OUT,
                      M, N,
                      BLOCK_M: tl.constexpr,
                      BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    b_ptrs = B + offs_n

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x = tl.load(x_ptrs, mask=mask, other=0.0)
    b = tl.load(b_ptrs, mask=mask_n, other=0.0)

    y = x + b[None, :]
    y = tl.maximum(y, 0.0)

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)

        BLOCK_M = 16
        BLOCK_N = 64 if N <= 64 else triton.next_power_of_2(N)
        BLOCK_M = min(triton.next_power_of_2(M), 16) if M < 16 else 16

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _bias_relu_kernel[grid](x, self.bias, out, M, N,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
