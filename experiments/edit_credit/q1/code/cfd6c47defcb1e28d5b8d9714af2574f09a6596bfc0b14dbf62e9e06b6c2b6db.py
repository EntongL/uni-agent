import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, in_features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * in_features
    offs = tl.arange(0, BLOCK)
    mask = offs < in_features
    vals = tl.load(base + offs, mask=mask, other=0.0)
    # Median of even-count set: average of the two middle order statistics.
    # Use rank counting: for a candidate value v, count how many elems < v and <= v.
    # We need the element at rank half-1 and rank half (0-indexed), half = n//2.
    n = in_features
    half = n // 2
    # lo_rank = half - 1 (0-indexed) -> the (half)-th smallest (1-indexed)
    # hi_rank = half -> the (half+1)-th smallest
    # Find value whose count of elements strictly less == rank.
    # For each candidate vals[i], less_i = sum(vals < vals[i]), le_i = sum(vals <= vals[i])
    # The element with rank r (0-indexed) satisfies less_i <= r < le_i.
    less = tl.sum(tl.broadcast_to(vals[:, None], (BLOCK, BLOCK)) < tl.broadcast_to(vals[None, :], (BLOCK, BLOCK)), axis=1)
    le = tl.sum(tl.broadcast_to(vals[:, None], (BLOCK, BLOCK)) <= tl.broadcast_to(vals[None, :], (BLOCK, BLOCK)), axis=1)
    lo_rank = half - 1
    hi_rank = half
    lo_val = tl.sum(tl.where((less <= lo_rank) & (lo_rank < le), vals, 0.0))
    hi_val = tl.sum(tl.where((less <= hi_rank) & (hi_rank < le), vals, 0.0))
    median = (lo_val + hi_val) / 2.0
    result = tl.math.tanh(median)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(self.in_features)
        _median_tanh_kernel[(x.shape[0],)](x, out, self.in_features, BLOCK=BLOCK)
        return out
