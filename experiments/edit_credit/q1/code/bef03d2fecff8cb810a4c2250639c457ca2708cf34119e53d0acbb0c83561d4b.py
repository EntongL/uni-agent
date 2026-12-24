import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_row_kernel(X, Out, row, N: tl.constexpr, BLOCK: tl.constexpr):
    base = X + row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('inf'))

    # Order-statistic ranks via lexicographic (value, index) comparison.
    lower = (N - 1) // 2
    upper = N // 2
    a = x[:, None]
    b = x[None, :]
    mi = mask[:, None]
    mj = mask[None, :]
    less = ((a < b) | ((a == b) & (offs[:, None] < offs[None, :]))) & (mi & mj)
    rank = tl.sum(less.to(tl.int32), axis=0)

    xs = tl.where(mask, x, 0.0)
    lo_val = tl.sum(tl.where(rank == lower, xs, 0.0))
    hi_val = tl.sum(tl.where(rank == upper, xs, 0.0))
    med = (lo_val + hi_val) * 0.5
    y = tl.math.tanh(med)
    tl.store(Out + row, y)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty(B, dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(N)
        for r in range(B):
            _median_tanh_row_kernel[(1,)](x, out, r, N=N, BLOCK=BLOCK)
        return out
