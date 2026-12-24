import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out,
                        N: tl.constexpr,
                        BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('inf'))

    # Lower / upper ranks (0-indexed) matching torch.median semantics.
    # Even N: N//2 - 1 and N//2 (average of the two middle).
    # Odd  N: (N-1)//2 for both (single middle).
    lower = (N - 1) // 2
    upper = N // 2

    # Rank of each element via lexicographic (value, index) comparison.
    # less[i, j] = xs[i] < xs[j]  OR  (xs[i] == xs[j] AND i < j)
    # Only valid (masked) elements participate; padding is masked out.
    a = x[:, None]
    b = x[None, :]
    mi = mask[:, None]
    mj = mask[None, :]
    less = ((a < b) | ((a == b) & (offs[:, None] < offs[None, :]))) & (mi & mj)
    rank = tl.sum(less.to(tl.int32), axis=0)  # rank[j] = # elements strictly before j

    # The element whose rank equals the target is that order statistic.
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
        _median_tanh_kernel[(B,)](x, out, N=N, BLOCK=BLOCK)
        return out
