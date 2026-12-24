import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, Out, scalar, N, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    mask = idx < N
    vals = tl.load(X + idx, mask=mask, other=float('inf'))
    vals = vals + scalar
    # Sort using iterative min-extraction.
    # To handle duplicates correctly, add a tiny index-based tiebreaker.
    eps = 1e-4
    keyed = vals + eps * idx.to(vals.dtype)
    result = tl.zeros([BLOCK], dtype=vals.dtype)
    remaining = keyed
    for i in range(N):
        cur_min = tl.min(remaining)
        # find the index of the minimum keyed value
        min_mask = (remaining == cur_min)
        min_idx = tl.min(tl.where(min_mask, idx, BLOCK))
        # recover original value: original = keyed - eps * idx
        cur_val = cur_min - eps * min_idx.to(vals.dtype)
        result = tl.where(idx == i, cur_val, result)
        remaining = tl.where(remaining == cur_min, float('inf'), remaining)
    tl.store(Out + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        n = x.numel()
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        block = 16
        while block < n:
            block *= 2
        _add_sort_kernel[(1,)](x, out, self.scalar, n, BLOCK=block)
        return out
