import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(x_ptr, out_ptr, numel, min_bin, max_bin, BINS: tl.constexpr, BLOCK: tl.constexpr):
    bin_width = (max_bin - min_bin) / BINS
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    offset = pid * BLOCK
    while offset < numel:
        idx = tl.arange(0, BLOCK)
        mask = idx < (numel - offset)
        vals = tl.load(x_ptr + offset + idx, mask=mask, other=0.0)
        vals = tl.maximum(vals, 0.0)
        bin_idx = tl.where(
            (vals >= min_bin) & (vals < max_bin),
            ((vals - min_bin) / bin_width).to(tl.int32),
            0,
        )
        bin_idx = tl.where(bin_idx >= BINS, BINS - 1, bin_idx)
        # scatter into output via atomic_add one element at a time is too slow
        # instead use a where-based accumulation with a fixed unroll
        # For BINS=100, we do 100 comparisons
        for b in range(0, BINS, 1):
            count = tl.sum(tl.where(bin_idx == b, 1.0, 0.0))
            tl.atomic_add(out_ptr + b, count)
        offset += num_progs * BLOCK


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        numel = x.numel()
        out = torch.zeros(self.bins, dtype=torch.float32, device=x.device)
        BLOCK = 1024
        grid_size = 256
        _histc_kernel[(grid_size,)](
            x, out, numel, self.min_bin, self.max_bin,
            BINS=self.bins, BLOCK=BLOCK,
        )
        return out
