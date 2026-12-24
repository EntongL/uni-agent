import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, M, N, BIG,
                      BM: tl.constexpr, BN: tl.constexpr, K_T: tl.constexpr):
    # tile laid out as [BM rows, BN cols]; reducing over the row axis (axis=0)
    # yields the per-column top values == torch.topk(x, k, dim=0).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    row = pid_m * BM + tl.arange(0, BM)
    col = pid_n * BN + tl.arange(0, BN)
    rmask = row < M
    cmask = col < N
    load_mask = rmask[:, None] & cmask[None, :]
    x = tl.load(X + row[:, None] * N + col[None, :], mask=load_mask, other=0.0)

    # tril (diagonal=0): valid (non-masked) entries are row >= col.
    valid = (row[:, None] >= col[None, :]) & load_mask

    # Finite sentinel (plain scalar arg; no Python float ops inside the kernel,
    # which the NPU Triton backend rejects): masked / out-of-range slots use
    # (-BIG, -BIG) so they sort below every real value and are dropped.
    neg_big = -BIG
    zero = tl.zeros([BN], dtype=x.dtype)

    # rank uses the row index (>= 0); masked rows use a negative sentinel so a
    # masked slot is never selected while a real value still exists in its col.
    s = tl.where(valid, x, neg_big)
    rank = tl.where(valid, row[:, None].to(x.dtype), neg_big)

    # partial top-k over all M rows, per column, descending
    for kk in tl.static_range(K_T):
        m = tl.max(s, axis=0)          # per-column max over rows  (1D, len BN)
        rk = tl.max(rank, axis=0)
        # match torch.topk(torch.tril(x, 0)): positives are the true top values;
        # non-positive (masked / negative / padded) slots read 0.0.
        m = tl.maximum(m, zero)
        # scalar-indexed 1D store: out[kk, c] = m[c]
        tl.store(Out + kk * N + col, m, mask=cmask)
        # drop only the selected real entry (masked slots keep rank=-BIG)
        sel = (s == m[None, :]) & (rank == rk[None, :])
        s = tl.where(sel, neg_big, s)
        rank = tl.where(sel, neg_big, rank)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        K = self.k
        BM = 16
        BN = 16
        grid_m = triton.cdiv(M, BM)
        grid_n = triton.cdiv(N, BN)
        # far below any real magnitude, finite, so -BIG sorts beneath all real values
        BIG = float(torch.finfo(x.dtype).max)
        # small init as insurance against any uninitialized out slot
        out = torch.zeros((K, N), device=x.device, dtype=x.dtype)
        _tril_topk_kernel[(grid_m, grid_n)](
            x, out, M, N, BIG,
            BM=BM, BN=BN, K_T=K,
        )
        return out
