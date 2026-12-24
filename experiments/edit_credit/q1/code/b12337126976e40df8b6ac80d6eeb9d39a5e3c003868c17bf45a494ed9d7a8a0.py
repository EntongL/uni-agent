import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, K_T: tl.constexpr):
    # tile laid out as [BM rows, BN cols]; tl.max(axis=0) reduces the row axis
    # to give the per-column max over rows == torch.topk(x, k, dim=0).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    row = pid_m * BM + tl.arange(0, BM)
    col = pid_n * BN + tl.arange(0, BN)
    rmask = row < M
    cmask = col < N
    load_mask = rmask[:, None] & cmask[None, :]
    x = tl.load(X + row[:, None] * N + col[None, :], mask=load_mask, other=0.0)
    # tril (diagonal=0): zero out the strictly-upper triangle
    tril_mask = (row[:, None] >= col[None, :]) & load_mask
    x = tl.where(tril_mask, x, 0.0)

    # partial top-k over all M rows, per column, descending
    for kk in range(K_T):
        m = tl.max(x, axis=0)  # shape [BN], max over rows
        out_row = kk * BM + tl.arange(0, BM)
        tl.store(Out + out_row[:, None] * N + col[None, :], m[None, :],
                 mask=cmask[None, :])
        # remove the selected per-column max so it is not re-selected
        x = tl.where(x == m[None, :], 0.0, x)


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
        out = torch.empty((K, N), device=x.device, dtype=x.dtype)
        _tril_topk_kernel[(grid_m, grid_n)](
            x, out, M, N, K,
            BM=BM, BN=BN, K_T=K,
        )
        return out
