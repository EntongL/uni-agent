import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_triu_bias_kernel(X, BIAS, OUT,
                            M, N,
                            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # Load x tile: shape (BLOCK_M, BLOCK_N) for batch pid_b
    x_ptrs = X + pid_b * M * N + rm[:, None] * N + rn[None, :]
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    x = tl.load(x_ptrs, mask=mask)

    # Clamp to [0, 1]
    x = tl.maximum(x, 0.0)
    x = tl.minimum(x, 1.0)

    # triu: zero out where row > col (lower triangle)
    triu_mask = rm[:, None] <= rn[None, :]
    x = tl.where(triu_mask & mask, x, 0.0)

    # Load bias tile
    b_ptrs = BIAS + rm[:, None] * N + rn[None, :]
    bias = tl.load(b_ptrs, mask=mask)

    # Add bias (bias added to entire tile including where triu zeroed)
    result = x + bias

    # Store
    out_ptrs = OUT + pid_b * M * N + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = triton.next_power_of_2(N)
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), B)
        _clamp_triu_bias_kernel[grid](x, self.bias, out, M, N,
                                      BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
