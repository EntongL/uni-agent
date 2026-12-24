import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, M, K, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row_idx = tl.arange(0, BLOCK)
    NEG = float("-3.4028234663852886e38")
    xptr = X + row_idx * M + pid
    x = tl.load(xptr, mask=row_idx < M, other=NEG)
    # lower triangle: keep where row >= col
    x = tl.where(row_idx >= pid, x, NEG)

    # rank of each value = number of valid values strictly greater than it
    rank = tl.sum((x > x[:, None]).to(tl.int32), 1)
    valid = (row_idx < M) & (row_idx >= pid) & (rank < K)

    # scatter out[rank][pid] = value
    optr = Out + rank * M + pid
    tl.store(optr, x, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = matrix_size
        self.k = k

    def forward(self, x):
        M = x.shape[0]
        K = self.k
        # fill with -max_float (never Inf) so positions are always comparable
        out = torch.full((K, M), -3.4028234663852886e38, device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(M)
        _tril_topk_kernel[(M,)](x, out, M, K, BLOCK=BLOCK)
        return out
