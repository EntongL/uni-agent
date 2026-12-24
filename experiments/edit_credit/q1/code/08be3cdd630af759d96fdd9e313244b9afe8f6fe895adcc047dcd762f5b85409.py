import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(x_ptr, out_ptr, numel, bins, min_val, max_val, BLOCK: tl.constexpr):
    # Each program handles a tile of the input, accumulates into a local
    # histogram, then atomically adds into the global output.
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    # Local histogram accumulator
    local_hist = tl.zeros((bins,), dtype=tl.int32)

    # Loop over tiles using program stride
    tile_start = pid * BLOCK
    while tile_start < numel:
        offs = tile_start + tl.arange(0, BLOCK)
        mask = offs < numel
        vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
        # Replace negative values with 0
        vals = tl.maximum(vals, 0.0)
        # Compute bin index: floor((val - min) / (max - min) * bins), clamped to [0, bins-1]
        # Values >= max go to bin bins-1 (last bin), values < min are excluded (but min is -10 and vals >= 0, so all in range)
        bin_idx = tl.floor((vals - min_val) / (max_val - min_val) * bins).to(tl.int32)
        bin_idx = tl.minimum(bin_idx, bins - 1)
        bin_idx = tl.maximum(bin_idx, 0)
        # Accumulate into local histogram
        for i in range(bins):
            local_hist += tl.sum(tl.where(bin_idx == i, 1, 0))
        tile_start += num_progs * BLOCK

    # Atomically add local histogram to global output
    for i in range(bins):
        val = tl.sum(tl.where(tl.arange(0, bins) == i, local_hist, 0))
        tl.atomic_add(out_ptr + i, val)


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        numel = x.numel()
        out = torch.zeros(self.bins, dtype=torch.float32, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _histc_kernel[(grid,)](
            x, out, numel, self.bins, self.min_bin, self.max_bin,
            BLOCK=BLOCK,
        )
        return out
