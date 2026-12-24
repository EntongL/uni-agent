import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _eq_min_kernel(X, T1, T2, OUT,
                   M, N,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    rm = offs_m[:, None]
    rn = offs_n[None, :]

    mask = (rm < M) & (rn < N)

    x = tl.load(X + rm * N + rn, mask=mask, other=0.0)
    t1 = tl.load(T1 + rm * N + rn, mask=mask, other=0.0)
    t2 = tl.load(T2 + rm * N + rn, mask=mask, other=0.0)

    eq = (x == t1).to(t2.dtype)
    res = tl.minimum(eq, t2)

    tl.store(OUT + rm * N + rn, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(*tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(*tensor2_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape[0], x.shape[1]
        BLOCK_M = 32
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _eq_min_kernel[grid](x, self.tensor1, self.tensor2, out, M, N,
                             BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
