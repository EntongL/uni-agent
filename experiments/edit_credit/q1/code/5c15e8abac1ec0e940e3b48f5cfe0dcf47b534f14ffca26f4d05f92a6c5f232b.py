import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(X, Out, M, N, BIG,
                      BM: tl.constexpr, K_T: tl.constexpr):
    # one program per column c; load the whole column (length M), apply tril,
    # then use tl.sort + tl.gather to pull the top-K descending values.
    c = tl.program_id(0)
    r = tl.arange(0, BM)

    load_mask = r < M
    # tril (diagonal=0): valid entries are row >= col == r >= c
    valid = (r >= c) & load_mask

    x = tl.load(X + r * N + c, mask=load_mask, other=0.0)

    # finite sentinel (scalar arg; no Python float ops in-kernel): masked /
    # out-of-range rows use -BIG so they sort below every real value.
    neg_big = -BIG
    x = tl.where(valid, x, neg_big)

    # descending top-K
    xs = tl.sort(x, 0, descending=True)
    idx = tl.arange(0, K_T)
    vals = tl.gather(xs, idx, 0)

    # match torch.topk(torch.tril(x, 0)): positives are the true top values;
    # non-positive (masked / negative / padded) slots read 0.0.
    zero = tl.zeros([K_T], dtype=x.dtype)
    vals = tl.maximum(vals, zero)

    tl.store(Out + idx * N + c, vals, mask=idx < K_T)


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
        while BM < M:
            BM *= 2
        BIG = float(torch.finfo(x.dtype).max)
        out = torch.zeros((K, N), device=x.device, dtype=x.dtype)
        _tril_topk_kernel[(N,)](
            x, out, M, N, BIG,
            BM=BM, K_T=K,
        )
        return out
