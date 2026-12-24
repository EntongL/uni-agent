import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(x_ptr, out_ptr, numel, bins, min_bin, max_bin, BLOCK: tl.constexpr):
    # Each program handles a chunk of elements, accumulates into local bins,
    # then atomically adds into the global histogram.
    bin_width = (max_bin - min_bin) / bins
    # local accumulator for this program's bins
    # We use a fixed-size local buffer via tl.zeros over a range of bins.
    # Since bins can be up to 100, we process in chunks of BINS_PER_BLOCK.
    BINS_PER_BLOCK: tl.constexpr = 128  # power of two >= typical bins

    # local histogram
    local_hist = tl.zeros((BINS_PER_BLOCK,), dtype=tl.int32)

    # loop over elements in chunks
    for start in range(0, numel, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < numel
        vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
        vals = tl.maximum(vals, 0.0)
        # compute bin index
        bin_idx = tl.where(vals < max_bin,
                           ((vals - min_bin) / bin_width).to(tl.int32),
                           bins - 1)
        bin_idx = tl.minimum(bin_idx, bins - 1)
        bin_idx = tl.maximum(bin_idx, 0)
        # accumulate into local_hist using one-hot scatter
        # one-hot: for each element, set 1 at its bin position
        one_hot = tl.where(tl.arange(0, BINS_PER_BLOCK)[None, :] == bin_idx[:, None], 1, 0)
        local_hist += tl.sum(one_hot, axis=0).to(tl.int32)

    # write out only the valid bins
    bin_offs = tl.arange(0, BINS_PER_BLOCK)
    mask_out = bin_offs < bins
    tl.atomic_add(out_ptr + bin_offs, local_hist, mask=mask_out)


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        out = torch.zeros(self.bins, device=x.device, dtype=torch.float32)
        numel = x.numel()
        BLOCK = 1024
        # grid of 1 program to avoid race; use single program with large block loop
        grid = (1,)
        _histc_kernel[grid](
            x, out, numel, self.bins, self.min_bin, self.max_bin,
            BLOCK=BLOCK,
        )
        return out
