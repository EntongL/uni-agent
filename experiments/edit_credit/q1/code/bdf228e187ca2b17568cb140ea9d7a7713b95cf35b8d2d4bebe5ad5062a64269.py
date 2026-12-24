import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(x_ptr, out_ptr,
                      M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr):
    """Per-column: take the K largest values of the lower-triangular part.

    x is (M, N) row-major.  Column j keeps rows i where i >= j.
    out is (K, N) row-major, out[k][j] = k-th largest value of column j.
    """
    pid = tl.program_id(0)          # column j
    offs_m = tl.arange(0, BM)
    offs_k = tl.arange(0, BN)

    x = tl.load(x_ptr + offs_m[:, None] * N + pid,
                mask=offs_m[:, None] < M, other=float('-inf'))

    # tril: keep lower triangle (row index >= col index j)
    tril_mask = offs_m[:, None] >= pid
    x = tl.where(tril_mask, x, float('-inf'))

    out_base = out_ptr + pid        # + k * N
    NEG = float('-inf')
    k_mask = (offs_k[:, None] < K) & (offs_k[:, None] >= 0)
    for k in range(K):
        row_max = tl.max(x, 0)
        tl.store(out_base + k * N, row_max, mask=k_mask)
        x = tl.where(x == row_max, NEG, x)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        K = self.k
        out = torch.empty((K, N), device=x.device, dtype=x.dtype)
        BM = triton.next_power_of_2(max(1, M))
        BN = triton.next_power_of_2(max(1, K))
        _tril_topk_kernel[(N,)](x, out, M, N, K, BM=BM, BN=BN)
        return out
