import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_rot90_kernel(X, Out, M, N, P, Q, thr,
                     BM: tl.constexpr, BN: tl.constexpr, BP: tl.constexpr, BQ: tl.constexpr):
    # out[m, n, p, q] = (x[m, N-1-n, P-1-q, Q-1-p] > thr)
    # (torch.rot90(mask, k=1, dims=(1, 2)))
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    pp = tl.program_id(2)
    pq = tl.program_id(3)

    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    p = pp * BP + tl.arange(0, BP)
    q = pq * BQ + tl.arange(0, BQ)

    # source indices
    sn = N - 1 - n
    sp = P - 1 - q
    sq = Q - 1 - p

    off = (
        (m[:, None, None, None] * N + sn[None, :, None, None]) * P
        + (sp[None, None, :, None] * Q + sq[None, None, None, :])
    )

    valid = (
        (m[:, None, None, None] < M) & (sn[None, :, None, None] < N)
        & (sp[None, None, :, None] < P) & (sq[None, None, None, :] < Q)
    )

    xv = tl.load(X + off, mask=valid, other=0.0)
    res = (xv > thr) & valid
    tl.store(Out + off, res, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        x = self.tensor
        M, N, P, Q = x.shape
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BM = min(16, M)
        BN = min(16, N)
        BP = min(16, P)
        BQ = min(16, Q)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), triton.cdiv(P, BP), triton.cdiv(Q, BQ))
        _gt_rot90_kernel[grid](x, out, M, N, P, Q, threshold,
                               BM=BM, BN=BN, BP=BP, BQ=BQ)
        return out
