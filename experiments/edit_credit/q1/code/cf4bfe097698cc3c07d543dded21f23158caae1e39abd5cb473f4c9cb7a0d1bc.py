import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_logical_or_kernel(
    X,           # *fp32 (M, N) input, row-major
    OUT,         # *i1 (M, N) bool output, row-major
    M, N,        # x is (M, N); reference episode is square 128x128
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    rm = offs_m[:, None]   # out row i
    rn = offs_n[None, :]   # out col j

    # out[i, j] = (relu(x[i,j]) != 0) OR (relu(x[j,i]) != 0)
    #           = (x[i,j] > 0)      OR (x[j,i] > 0)
    a_mask = (rm < M) & (rn < N)          # A = x[i, j]
    b_mask = (rn < M) & (rm < N)          # B = x[j, i]: row=j<N?need j<M ; col=i<M?need i<N

    a = tl.load(X + rm * N + rn, mask=a_mask, other=0.0)
    b = tl.load(X + rn * N + rm, mask=b_mask, other=0.0)

    res = (a > 0.0) | (b > 0.0)

    tl.store(OUT + rm * N + rn, res, mask=a_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N), device=x.device, dtype=torch.bool)

        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _relu_logical_or_kernel[grid](
            x, out, M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
