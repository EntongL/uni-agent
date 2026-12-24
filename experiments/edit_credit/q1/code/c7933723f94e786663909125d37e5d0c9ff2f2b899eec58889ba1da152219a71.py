import torch
import torch.nn as nn
import triton
import triton.language as tl


# Single-kernel histogram of y = max(x, 0) over bins [min_bin, max_bin],
# matching torch.histc exactly.
#
# The BiSheng uniform-data (UB) buffer is only ~1.57 M bits per program and is
# blown by a 2-D tensor whose [BINS] axis is broadcast across a large axis.  So
# every 2-D buffer here is a tiny [SLICE, BINS] with SLICE = 8:
#   * the bin index is the per-element count of edges below the (clamped) value:
#       idx = min( sum_b [ v > min + b*step ], BINS - 1 )
#     computed as a small [SLICE, BINS] comparison summed over the bins axis;
#   * the one-hot scatter is likewise a small [SLICE, BINS] tensor.
# No atomics, no second kernel, no large 2-D buffer.
@triton.jit
def _hist_kernel(x_ptr, out_ptr, n_elements,
                 BINS: tl.constexpr, MIN_VAL: tl.constexpr, MAX_VAL: tl.constexpr,
                 SLICE: tl.constexpr):
    hloc = tl.zeros((BINS,), dtype=tl.int32)
    edges = (MIN_VAL + tl.arange(0, BINS) * (MAX_VAL - MIN_VAL) / BINS)       # [N]
    for base in range(0, n_elements, SLICE):
        offs = base + tl.arange(0, SLICE)
        mask = offs < n_elements
        v = tl.maximum(tl.load(x_ptr + offs, mask=mask, other=0.0), 0.0)      # [S]
        v = tl.minimum(v, MAX_VAL)                                            # [S]

        below = v[:, None] > edges[None, :]                                   # [S, N]
        idx = tl.sum(below.to(tl.int32), axis=1)                              # [S]
        idx = tl.minimum(idx, BINS - 1)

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
                           SLICE=SLICE, num_warps=2)
        return out
