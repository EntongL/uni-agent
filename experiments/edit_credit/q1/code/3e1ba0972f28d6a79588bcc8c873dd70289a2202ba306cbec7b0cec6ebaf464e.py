import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, M, N, K, neg_inf,
                      BLOCK_M: tl.constexpr, K_T: tl.constexpr):
    col = tl.program_id(0)
    # row offset for the current 1D tile
    off = tl.arange(0, BLOCK_M)
    for base in range(0, M, BLOCK_M):
        r = base + off
        mask = r < M
        x = tl.load(X + r * N + col, mask=mask, other=neg_inf)
        # tril: keep only row >= col (diagonal=0)
        x = tl.where(r >= col, x, neg_inf)
        for kk in range(K_T):
            m = tl.max(x)
            out_idx = kk * BLOCK_M + off
            tl.store(Out + out_idx, m)
            x = tl.where(r == kk, neg_inf, x)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        K = self.k
        BLOCK_M = 16
        out = torch.empty((K, N), device=x.device, dtype=x.dtype)
        neg_inf = float("-inf")
        _tril_topk_kernel[(N,)](
            x, out, M, N, K, neg_inf,
            BLOCK_M=BLOCK_M, K_T=K,
        )
        return out
