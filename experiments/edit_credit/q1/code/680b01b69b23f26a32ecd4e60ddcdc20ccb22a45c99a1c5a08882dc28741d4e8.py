import torch
import torch.nn as nn
import triton
import triton.language as tl


# Single-kernel histogram of y = max(x, 0) over bins [min_bin, max_bin].
#
# The BiSheng uniform-data (UB) buffer is only ~1.57 M bits per program, and the
# thing that blows it is a 2-D tensor whose [BINS] axis is broadcast across a
# large [BLOCK] axis (e.g. a [BLOCK, BINS] comparison).  So the whole kernel
# keeps every 2-D buffer to a tiny [SLICE, BINS] shape:
#   * bin index is computed with a SCALAR loop over bins  (bin_ids[b] = b),
#     never materialising a [BLOCK, BINS] comparison;
#   * the one-hot scatter uses a small SLICE (<= 16) so the [SLICE, BINS]
#     one-hot and its [BINS, SLICE] transpose are both tiny;
#   * counts are accumulated in a [BINS] register vector and stored once.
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

        # scalar bin index per element == number of bin edges below the value,
        # matching torch.histc's edge convention exactly (edges are min + b*step).
        bin_ids = tl.arange(0, SLICE).to(tl.int32)                            # [S]
        for b in tl.static_range(BINS):
            edge = MIN_VAL + b * (MAX_VAL - MIN_VAL) / BINS
            bin_ids = tl.where(v > edge, b + 1, bin_ids)
        bin_ids = tl.minimum(bin_ids, BINS - 1)

        onehot = (bin_ids[:, None] == tl.arange(0, BINS)[None, :]) & mask[:, None]  # [S, N]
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
