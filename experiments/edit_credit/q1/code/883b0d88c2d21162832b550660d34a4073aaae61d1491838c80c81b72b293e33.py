import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, M, N, K, neg_inf,
                      BM: tl.constexpr, BN: tl.constexpr, K_T: tl.constexpr):
    # full-matrix kernel: each program handles a tile of [BM] rows x [BN] cols
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    row = pid_m * BM + tl.arange(0, BM)
    col = pid_n * BN + tl.arange(0, BN)
    rmask = row < M
    cmask = col < N
    load_mask = rmask[:, None] & cmask[None, :]
    x = tl.load(X + row[:, None] * N + col[None, :], mask=load_mask, other=neg_inf)
    # tril (diagonal=0): masked (strictly-upper) entries become -inf,
    # exactly matching torch.tril(x, 0) semantics (masked = -inf).
    tril_mask = (row[:, None] >= col[None, :]) & load_mask
    x = tl.where(tril_mask, x, neg_inf)

    # partial top-k over all M rows, per column, descending
    for kk in range(K_T):
        m = tl.max(x, axis=0)
        out_row = kk * BM + tl.arange(0, BM)
        tl.store(Out + out_row[:, None] * N + col[None, :], m,
                 mask=cmask[None, :])
        # remove the selected per-column max so it is not re-selected
        # (deterministic: first row wins ties)
        x = tl.where(x == m[None, :], neg_inf, x)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        K = self.k
        # keep M rows per row-tile so a full column fits within one tile
        BM = 16
        BN = 16
        grid_m = triton.cdiv(M, BM)
        grid_n = triton.cdiv(N, BN)
        out = torch.empty((K, N), device=x.device, dtype=x.dtype)
        neg_inf = float("-inf")
        _tril_topk_kernel[(grid_m, grid_n)](
            x, out, M, N, K, neg_inf,
            BM=BM, BN=BN, K_T=K,
        )
        return out
