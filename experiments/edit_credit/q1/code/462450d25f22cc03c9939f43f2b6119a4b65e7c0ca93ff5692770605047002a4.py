import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(x_ptr, out_ptr, numel, min_bin, max_bin, BINS: tl.constexpr, BLOCK: tl.constexpr):
    bin_width = (max_bin - min_bin) / BINS
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    local_hist = tl.zeros((BINS,), dtype=tl.float32)

    offset = pid * BLOCK
    while offset < numel:
        idx = tl.arange(0, BLOCK)
        mask = idx < (numel - offset)
        vals = tl.load(x_ptr + offset + idx, mask=mask, other=0.0)
        vals = tl.maximum(vals, 0.0)
        bin_idx = tl.where(
            (vals >= min_bin) & (vals < max_bin),
            ((vals - min_bin) / bin_width).to(tl.int32),
            -1,
        )
        bin_idx = tl.where(bin_idx < 0, 0, bin_idx)
        bin_idx = tl.where(bin_idx >= BINS, BINS - 1, bin_idx)
        for b in tl.range(BINS):
            local_hist += tl.sum(tl.where(bin_idx == b, 1.0, 0.0))
        offset += num_progs * BLOCK

    tl.atomic_add(out_ptr + tl.arange(0, BINS), local_hist)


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
        grid = (min(256, (numel + BLOCK - 1) // BLOCK),)
        _histc_kernel[(grid,)](
            x, out, numel, self.min_bin, self.max_bin,
            BINS=self.bins, BLOCK=BLOCK,
        )
        return out
