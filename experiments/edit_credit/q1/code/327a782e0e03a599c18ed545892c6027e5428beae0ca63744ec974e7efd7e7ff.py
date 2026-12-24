import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _softmax_count_nonzero_kernel(X, Y, M, N, BM: tl.constexpr, BN: tl.constexpr):
    # X: (M, N) row-major, softmax along dim 0 (column), count_nonzero along dim 1 (row)
    r = tl.arange(0, BM)
    c = tl.arange(0, BN)
    mrow = tl.max_contiguous(tl.multiple_of(r, BM), BM)
    mcol = tl.max_contiguous(tl.multiple_of(c, BN), BN)
    mask_r = r < M
    mask_c = c < N

    base = X + r[:, None] * N + c[None, :]
    x = tl.load(base, mask=mask_r[:, None] & mask_c[None, :])
    x = x.to(tl.float32)

    # softmax along dim 0 -> reduce over r (axis 0)
    mx = tl.max(x, 0)
    mx = tl.where(tl.isinf(mx), 0.0, mx)
    ex = tl.exp(x - mx[:, None])
    s = tl.sum(ex, 0)
    s = tl.where(s == 0.0, 1.0, s)
    sm = ex / s[None, :]

    # count_nonzero along dim 1 -> reduce over c (axis 1)
    nz = (sm != 0.0).to(tl.int32)
    cnt = tl.sum(nz, 1)

    ybase = Y + r
    tl.store(ybase, cnt, mask=mask_r)


def _next_pow2(v):
    p = 1
    while p < v:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        M = x.size(0)
        N = x.size(1)
        BM = _next_pow2(M)
        BN = _next_pow2(N)
        out = torch.empty((M,), device=x.device, dtype=torch.int64)
        _softmax_count_nonzero_kernel[(1,)](x, out, M, N, BM, BN)
        return out
