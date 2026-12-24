import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(x_ptr, out_ptr, N, bins, min_bin, max_bin, BLOCK: tl.constexpr):
    # Each program handles a tile of elements; accumulate into local bins
    # then atomically add to global histogram.
    pid = tl.program_id(0)
    # loop tiles across the flattened input
    num_progs = tl.num_programs(0)
    # compute bin width
    bin_width = (max_bin - min_bin) / bins
    # local histogram register
    local_hist = tl.zeros((bins,), dtype=tl.int32)
    for offset in range(pid * BLOCK, N, num_progs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(x_ptr + idx, mask=mask, other=0.0)
        vals = tl.maximum(vals, 0.0)
        # bin index: floor((val - min_bin) / bin_width), clamp to [0, bins-1]
        # values >= max_bin go to last bin (bins-1), values < min_bin -> 0
        bin_idx = tl.floor((vals - min_bin) / bin_width).to(tl.int32)
        bin_idx = tl.minimum(tl.maximum(bin_idx, 0), bins - 1)
        # accumulate into local_hist via one-hot scatter
        # use tl.where over bin range
        for b in tl.range(0, bins):
            local_hist += tl.sum(tl.where(bin_idx == b, 1, 0).to(tl.int32))
    # atomic add to global
    tl.atomic_add(out_ptr + tl.arange(0, bins), local_hist)


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        out = torch.zeros(self.bins, dtype=torch.float32, device=x.device)
        N = x.numel()
        BLOCK = 1024
        grid = (256,)
        _histc_kernel[(grid,)](x, out, N, self.bins, self.min_bin, self.max_bin, BLOCK=BLOCK)
        return out
