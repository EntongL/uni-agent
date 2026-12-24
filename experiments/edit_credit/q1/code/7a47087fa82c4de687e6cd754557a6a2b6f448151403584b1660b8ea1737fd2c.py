import torch
import triton
import triton.language as tl


@triton.jit
def _rank2_log_transpose(X, Y, R, C, M, N, BLK: tl.constexpr):
    r0 = tl.arange(0, BLK)
    c0 = tl.arange(0, BLK)
    for i in tl.range(0, R, BLK):
        for j in tl.range(0, C, BLK):
            ii = i + r0
            jj = j + c0
            m = ii < M
            n = jj < N
            # source x[i, j], contiguous rows of length C
            src = tl.load(X + ii[:, None] * C + jj[None, :], mask=(m[:, None] & n[None, :]))
            v = tl.log(src)
            # destination x[j, i], contiguous rows of length R
            dst = j * R + i + c0[None, :] * R + r0[:, None]
            tl.store(Y + dst, v, mask=(n[:, None] & m[None, :]))


@triton.jit
def _rank1_log(X, Y, L, BLK: tl.constexpr):
    k0 = tl.arange(0, BLK)
    for i in tl.range(0, L, BLK):
        k = i + k0
        v = tl.load(X + k, mask=k < L)
        tl.store(Y + k, tl.log(v), mask=k < L)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_expr):
        super().__init__()
        self.einsum_expr = einsum_expr
        self._plan = None

    def _make_plan(self, expr):
        LHS, RHS = expr.split("->")
        LHS = LHS.replace(" ", "")
        RHS = RHS.replace(" ", "")
        rank = len(RHS)
        # out index k <- src index p[k] (RHS char -> LHS char position)
        p = [LHS.index(ch) for ch in RHS]
        # perm[k] = dim of x that feeds out dim k
        perm = [0] * rank
        for k in range(rank):
            perm[p[k]] = k
        return rank, tuple(perm)

    def forward(self, x):
        x = x.contiguous()
        rank, perm = self._make_plan(self.einsum_expr)
        if rank != 2:
            return x
        R, C = int(x.shape[0]), int(x.shape[1])
        M, N = R, C
        if perm == (1, 0):
            M, N = C, R
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        if M <= 1 and N <= 1:
            _rank1_log[(1,)](x, out, M * N, BLK=16)
            return out
        _rank2_log_transpose[(1,)](x, out, R, C, M, N, BLK=16)
        return out
