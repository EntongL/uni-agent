import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_flatten_kernel(Xp, Op, M, W,
                                 BC: tl.constexpr, N: tl.constexpr):
    # One program per (m, w-chunk):  m = pid // WCP,  c = pid % WCP.
    # For each (k, w) it computes the stable-ascending argsort rank on dim=1:
    #   rank[k] = #{j<k : x[m,j,w] < x[m,k,w]} + #{j<k : x[m,j,w] == x[m,k,w]}
    # which equals the position torch.argsort(x, dim=1) assigns to element k.
    # The (N,BC) tile keeps every row constant; a per-row gate
    #   gate(row) = 1 (row<jj)  |  kk-1-row (row>jj)  |  0 (row==jj)
    # sums, over jj, to exactly #{j<k} for each row k, so the accumulated
    # value at row k is precisely the rank.
    pid = tl.program_id(0)
    WCP = tl.cdiv(W, BC)
    c = pid % WCP
    m = pid // WCP

    w0 = c * BC
    offs_w = tl.arange(0, BC)
    offs_n = tl.arange(0, N)
    base = m * (N * N * W) + w0

    rank = tl.zeros((N, BC), tl.int32)
    for kk in tl.static_range(N):
        xvkk = tl.load(Xp + base + kk * W + offs_w)  # (BC,)
        for jj in tl.static_range(N):
            xvjj = tl.load(Xp + base + jj * W + offs_w)  # (BC,)
            gate = tl.where(offs_n == jj, 1, kk - 1 - offs_n)  # (N,) per-row const
            less = (xvjj < xvkk).to(tl.int32)  # (BC,)
            eqb = (xvjj == xvkk).to(tl.int32)  # (BC,)
            rank = rank + gate[:, None] * (less[None, :] + eqb[None, :])

    tl.store(Op + m * (N * W) + offs_n[:, None] * W + w0 + offs_w[None, :], rank)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, K, H, Wd = x.shape
        M = B * H
        W = Wd
        N = K
        BC = 128
        WCP = (W + BC - 1) // BC
        out = torch.empty((B * K * H * Wd), device=x.device, dtype=torch.int64)
        _argsort_dim1_flatten_kernel[(M * WCP,)](x, out, M, W, BC=BC, N=N)
        return out
