import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_sub_kernel(X, SUB, OUT,
                     M, N,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x_ptrs = X + rm[:, None] * N + rn[None, :]
    x_mask = (rm[:, None] < M) & (rn[None, :] < N)
    x = tl.load(x_ptrs, mask=x_mask, other=0.0)

    # silu(x) = x * sigmoid(x)
    sigmoid_x = tl.sigmoid(x)
    silu_x = x * sigmoid_x

    sub = tl.load(SUB + rn)
    out = silu_x - sub[None, :]

    out_ptrs = OUT + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, out, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.sub = nn.Parameter(torch.randn(in_features))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)

        BLOCK_M = 16
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _silu_sub_kernel[grid](x, self.sub, out, M, N,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
