import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, in_features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * in_features
    # Load the full row
    offs = tl.arange(0, BLOCK)
    mask = offs < in_features
    vals = tl.load(base + offs, mask=mask, other=0.0)
    # Median: for even count, average of two middle elements.
    # Use sort via tl.sort (available in triton)
    sorted_vals = tl.sort(vals)
    # in_features is even (128). median = (sorted[n/2 - 1] + sorted[n/2]) / 2
    n = in_features
    half = n // 2
    # gather the two middle values
    idx_lo = half - 1
    idx_hi = half
    lo = tl.sum(tl.where(offs == idx_lo, sorted_vals, 0.0))
    hi = tl.sum(tl.where(offs == idx_hi, sorted_vals, 0.0))
    median = (lo + hi) / 2.0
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
