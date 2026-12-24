import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(x_ptr, out_ptr, numel, min_bin, max_bin,
                  bins: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    bin_width = (max_bin - min_bin) / bins

    base = pid * BLOCK
    step = num_progs * BLOCK
    for off in range(base, numel, step):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < numel
        vals = tl.load(x_ptr + idx, mask=mask, other=0.0)
        vals = tl.maximum(vals, 0.0)
        bin_idx = tl.floor((vals - min_bin) / bin_width).to(tl.int32)
        bin_idx = tl.minimum(bin_idx, bins - 1)
        bin_idx = tl.maximum(bin_idx, 0)
        for b in range(0, bins):
            count = tl.sum(tl.where(bin_idx == b, 1, 0), axis=0)
            tl.atomic_add(out_ptr + b, count)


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
        grid = (256,)
        _histc_kernel[grid](
            x, out, numel, self.min_bin, self.max_bin,
            bins=self.bins, BLOCK=BLOCK,
        )
        return out
