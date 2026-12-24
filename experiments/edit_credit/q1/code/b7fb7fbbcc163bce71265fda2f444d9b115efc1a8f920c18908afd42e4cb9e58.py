import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(Xp, Op, M, K, N,
                      BLOCK_M: tl.constexpr):
    col = tl.program_id(0)
    rows = tl.arange(0, BLOCK_M)
    rmask = rows < M
    vals = tl.load(Xp + rows * N + col, mask=rmask, other=float('-inf'))
    # zero out strictly upper triangle: element (row, col) is upper if row < col
    vals = tl.where(rows < col, float('-inf'), vals)
    out = tl.zeros([BLOCK_M], dtype=Xp.dtype.element_ty)
    for i in tl.range(0, K):
        m = tl.max(vals)
        out = tl.where(rows == i, m, out)
        # first-encountered (stable) tiebreak: mask the LARGEST row index equal to m
        idx = tl.argmax((vals == m).to(tl.int32))
        vals = tl.where(rows == idx, float('-inf'), vals)
    optrs = Op + rows * N + col
    tl.store(optrs, out, mask=rows < K)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        M, N = x.shape
        K = self.k
        out = torch.empty((K, N), device=x.device, dtype=x.dtype)
        BLOCK_M = triton.next_power_of_2(max(M, 1))
        _tril_topk_kernel[(N,)](x, out, M, K, N, BLOCK_M=BLOCK_M)
        return out
