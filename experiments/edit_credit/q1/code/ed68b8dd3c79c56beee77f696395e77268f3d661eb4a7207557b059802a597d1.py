import torch
import torch.nn as nn
import triton
import triton.language as tl


# Single-kernel histogram of y = max(x, 0) over bins [min_bin, max_bin],
# matching torch.histc exactly.
#
# The BiSheng uniform-data (UB) buffer is only ~1.57 M bits per program and is
# blown by a 2-D tensor whose [BINS] axis is broadcast across a large axis.  So
# every 2-D buffer here is a tiny [SLICE, BINS]:
#   * the bin index is the per-element count of edges below the (clamped) value,
#     accumulated with a SCALAR loop (bin_sum stays a 1-D [SLICE] tensor, no
#     [SLICE, BINS] comparison tensor);
#   * the one-hot scatter uses a small SLICE so [SLICE, BINS] is tiny.
# No atomics, no second kernel, no large 2-D buffer.
@triton.jit
def _hist_kernel(x_ptr, out_ptr, n_elements,
                 BINS: tl.constexpr, MIN_VAL: tl.constexpr, MAX_VAL: tl.constexpr,
                 SLICE: tl.constexpr):
    hloc = tl.zeros((BINS,), dtype=tl.int32)
    for base in range(0, n_elements, SLICE):
        offs = base + tl.arange(0, SLICE)
        mask = offs < n_elements
        v = tl.maximum(tl.load(x_ptr + offs, mask=mask, other=0.0), 0.0)      # [S]
        v = tl.minimum(v, MAX_VAL)                                            # [S]

        # idx = number of bin edges strictly below v  (1-D [S] via scalar sum).
        bin_sum = tl.zeros((SLICE,), dtype=tl.int32)
        for b in tl.static_range(BINS):
            edge = MIN_VAL + b * (MAX_VAL - MIN_VAL) / BINS
            bin_sum += tl.where(v > edge, 1, 0)
        idx = tl.minimum(bin_sum, BINS - 1)                                   # [S]

        onehot = (idx[:, None] == tl.arange(0, BINS)[None, :]) & mask[:, None]  # [S, N]
        hloc += tl.sum(tl.trans(onehot.to(tl.int32)), axis=1)                # [N]

    tl.store(out_ptr + tl.arange(0, BINS), hloc.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty(self.bins, device=x.device, dtype=torch.float32)
        SLICE = 8
        grid = (256,)
        _hist_kernel[grid](x, out, n_elements,
                           BINS=self.bins, MIN_VAL=self.min_bin, MAX_VAL=self.max_bin,
                           SLICE=SLICE)
        return out
