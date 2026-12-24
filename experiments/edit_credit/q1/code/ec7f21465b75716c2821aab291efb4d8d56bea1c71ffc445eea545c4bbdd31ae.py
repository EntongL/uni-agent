import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(X, Out, N, K, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N

    # Load the whole row (N is a power-of-two multiple of K here).
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float("-inf"))

    # NaN != NaN, so (x == x) is False only for NaN; mask NaNs to -inf.
    vals = tl.where(x == x, x, float("-inf"))

    # Iteratively select the top-K values (descending) and sum them.
    acc = tl.zeros((), dtype=x.dtype)
    for _ in tl.static_range(K):
        mx = tl.max(vals)
        acc += mx
        vals = tl.where(vals == mx, float("-inf"), vals)

    tl.store(Out + row, acc)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super().__init__()
        self.input_size = input_size
        self.k = k

    def forward(self, x):
        batch = x.shape[0]
        N = self.input_size
        K = self.k
        out = torch.empty(batch, dtype=x.dtype, device=x.device)
        _topk_nansum_kernel[(batch,)](x, out, N, K, BLOCK=N)
        return out
