import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(X, Out, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    vals = tl.load(base + offs)

    # Sort descending.  NaN values must sink to the end so they never occupy
    # the top-K slots (torch.topk / torch.sort both treat NaN as largest and
    # place them at the front for descending order).  Use a masked compare:
    # treat NaN as -inf on both sides so it sorts to the bottom.
    for i in tl.static_range(1, BLOCK_SIZE):
        v = tl.where(offs == i, vals, 0.0)
        v = tl.where(tl.isfinite(v), v, float("-inf"))
        other = tl.where(tl.isfinite(vals), vals, float("-inf"))
        # vals[j] = max(vals[j], v) for every j != i  -> pushes v rightwards
        vals = tl.where(other < v, v, vals)
        # restore the original (possibly NaN) value at slot i
        vals = tl.where(offs == i, v, vals)

    # nansum of the first K (largest, non-NaN) values
    mask_k = offs < K
    topk_vals = tl.where(mask_k, vals, 0.0)
    topk_vals = tl.where(tl.isfinite(topk_vals), topk_vals, 0.0)
    total = tl.sum(topk_vals, axis=0)
    tl.store(Out + row, total)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        out = torch.empty((N,), device=x.device, dtype=x.dtype)
        _topk_nansum_kernel[(N,)](x, out, self.k, BLOCK_SIZE=self.input_size)
        return out
