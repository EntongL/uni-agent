import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, M, N, BIG,
                      BM: tl.constexpr, BN: tl.constexpr, K_T: tl.constexpr):
    # row-major tile: rows x = pid_m*BM.., cols c = pid_n*BN..
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    r = pid_m * BM + tl.arange(0, BM)
    c = pid_n * BN + tl.arange(0, BN)
    rmask = r < M
    cmask = c < N
    load_mask = rmask[:, None] & cmask[None, :]
    x = tl.load(X + r[:, None] * N + c[None, :], mask=load_mask, other=0.0)

    # tril (diagonal=0): valid (non-masked) entries are row >= col.
    valid = (r[:, None] >= c[None, :]) & load_mask

    # finite sentinel (scalar arg; no Python float ops in-kernel): masked /
    # out-of-range entries use -BIG so they sort below every real value and are
    # never chosen while a real value still exists in the same column.
    neg_big = -BIG
    s = tl.where(valid, x, neg_big)

    # partial top-K over all M rows, per column, descending (raw tril values,
    # positives then negatives, exactly matching torch.topk).
    for kk in tl.static_range(K_T):
        m = tl.max(s, axis=0)          # per-column max over rows (1D, len BN)
        tl.store(Out + kk * N + c, m, mask=cmask)
        # drop the selected real entry; masked slots keep s=-BIG so they stay
        # below every real value and are never selected.
        sel = s == m[None, :]
        s = tl.where(sel, neg_big, s)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        K = self.k
        BM = 1
        while BM < M:
            BM *= 2
        BN = 1
        while BN < N:
            BN *= 2
        BIG = float(torch.finfo(x.dtype).max)
        out = torch.empty((K, N), device=x.device, dtype=x.dtype)
        _tril_topk_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, out, M, N, BIG,
            BM=BM, BN=BN, K_T=K,
        )
        return out
