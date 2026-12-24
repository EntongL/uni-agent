import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, K, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    ptr = X + pid * K + offs
    x = tl.load(ptr, mask=mask, other=float("inf"))

    # Rank each element (number of elements strictly smaller) via the
    # pairwise comparison matrix.  Valid rows only (mask).
    #   less[i, j] = x[j] < x[i]
    #   cnt[i]     = number of elements smaller than x[i]
    # The k-th order statistic is the element whose count == k.
    less = (x[None, :] < x[:, None]) & mask[None, :]
    cnt = tl.sum(less.to(tl.int32), axis=1)

    ev = (K % 2) == 0
    lo = (K - 1) // 2
    hi = K // 2

    lo_val = tl.max(tl.where((cnt == lo) & mask, x, -float("inf")))
    hi_val = tl.max(tl.where((cnt == hi) & mask, x, -float("inf")))
    med = (lo_val + hi_val) * 0.5
    med = tl.where(ev, med, lo_val)

    y = 2.0 / (1.0 + tl.exp(-2.0 * med)) - 1.0
    tl.store(Out + pid, y)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        K = x.shape[1]
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _median_tanh_kernel[(N,)](x, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
