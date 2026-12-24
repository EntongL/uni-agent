import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, M, K, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row_idx = tl.arange(0, BLOCK)
    mask = row_idx < M
    xptr = X + row_idx * M + pid
    x = tl.load(xptr, mask=mask, other=float("-inf"))
    # lower triangle: keep where row >= col
    x = tl.where(row_idx >= pid, x, float("-inf"))

    # find threshold t = (K+1)-th largest value in this column
    # cnt(v) = number of valid values > v
    thr = float("-inf")
    for _ in range(K + 1):
        cnt = tl.sum((x > thr).to(tl.int32), 0)
        thr = tl.where(cnt >= 1, tl.max(tl.where(x > thr, x, float("-inf"))), thr)

    # rank of each value = number of valid values strictly greater than it
    rank = tl.sum((x > x[:, None]).to(tl.int32), 1)
    valid = (row_idx < M) & (row_idx >= pid)
    out = tl.where((rank < K) & valid, x, float("-inf"))

    # scatter out[rank][pid] = value
    optr = Out + rank * M + pid
    tl.store(optr, out, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        M = x.shape[0]
        K = self.k
        out = torch.full((K, M), float("-inf"), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(M)
        _tril_topk_kernel[(M,)](x, out, M, K, BLOCK=BLOCK)
        return out
