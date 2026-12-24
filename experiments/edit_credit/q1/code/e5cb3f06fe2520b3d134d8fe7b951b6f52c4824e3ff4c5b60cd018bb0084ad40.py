import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(X, Out, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)

    # Load the row; map NaN -> -inf so NaNs sort to the END and never occupy a
    # top-K slot.  torch.topk on a NaN-containing tensor returns the NaN values
    # in the top-k (NaN sorts first for descending order) and torch.nansum then
    # drops them, so the reference result is exactly the sum of the k largest
    # FINITE values.  `vals` holds no NaN from here on.
    raw = tl.load(base + offs)
    vals = tl.where(tl.isfinite(raw), raw, float("-inf"))

    # Selection sort (descending).  Iteration i finds the largest element of the
    # un-sorted suffix [i, BLOCK_SIZE) via masked tl.argmax and moves it into
    # slot i.  Looping i from 0 to BLOCK_SIZE-1 puts the k largest values in
    # slots [0, k).
    for i in tl.range(0, BLOCK_SIZE):
        rest = tl.where(offs >= i, vals, float("-inf"))
        idx = tl.argmax(rest, axis=0)
        v = tl.max(rest, axis=0)
        vals = tl.where(offs == idx, float("-inf"), vals)
        vals = tl.where(offs == i, v, vals)

    # nansum of the first K (largest, finite) values.  vals holds no NaN, so
    # this is a plain sum; the finite guard keeps it robust regardless.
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
