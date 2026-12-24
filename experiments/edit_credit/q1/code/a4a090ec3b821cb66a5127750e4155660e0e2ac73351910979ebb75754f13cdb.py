import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_rot90_kernel(X, OUT, threshold,
                     N, M, P, Q,
                     BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr,
                     BLOCK_P: tl.constexpr, BLOCK_Q: tl.constexpr):
    n = tl.program_id(0)
    m = tl.program_id(1)
    b = tl.program_id(2)

    # source tile (m, q); store to (p, n)
    p = P - 1 - m
    q = n

    rm = m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = n * BLOCK_N + tl.arange(0, BLOCK_N)
    rp = p * BLOCK_P + tl.arange(0, BLOCK_P)
    rq = q * BLOCK_Q + tl.arange(0, BLOCK_Q)

    # X[b, m, q, n] -> OUT[b, p, n, q]
    x_ptrs = X + (b * N + rm)[:, None, None, None] * N * P * Q \
        + rq[None, :, None, None] * Q \
        + rn[None, None, :, None]

    mask = ((rm[:, None, None, None] < M) & (rq[None, :, None, None] < P)
            & (rn[None, None, :, None] < Q))

    val = tl.load(x_ptrs, mask=mask, other=0.0)
    gtv = val > threshold

    o_ptrs = OUT + (b * N + rp)[:, None, None, None] * N * P * Q \
        + rn[None, :, None, None] * P * Q \
        + rq[None, None, :, None] * Q

    tl.store(o_ptrs, gtv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        t = self.tensor
        B, N, M, P = t.shape
        Q = M  # rot90 swaps (1,2); output has shape (B, M, N, P)
        out = torch.empty((B, M, N, P), dtype=torch.bool, device=t.device)

        BN = 16
        BM = 16
        BP = 16
        BQ = 16

        grid = (triton.cdiv(Q, BN), triton.cdiv(M, BM), B)
        _gt_rot90_kernel[grid](t, out, threshold, N, M, P, Q,
                               BLOCK_N=BN, BLOCK_M=BM, BLOCK_P=BP, BLOCK_Q=BQ)
        return out
