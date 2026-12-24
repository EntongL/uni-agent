import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(X, OUT, N, MIN_VAL, MAX_VAL, BINS: tl.constexpr, TILE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = N
    chunk = (total + num_progs - 1) // num_progs
    start = pid * chunk
    end = tl.minimum(start + chunk, total)

    bin_width = (MAX_VAL - MIN_VAL) / BINS

    i = start
    while i < end:
        offs = i + tl.arange(0, TILE)
        mask = offs < end
        vals = tl.load(X + offs, mask=mask, other=-9999.0)
        vals = tl.maximum(vals, 0.0)
        idx = ((vals - MIN_VAL) / bin_width).to(tl.int32)
        idx = tl.minimum(idx, BINS - 1)
        valid = (vals >= MIN_VAL) & (vals <= MAX_VAL) & mask
        for b in range(BINS):
            cnt = tl.sum(((idx == b) & valid).to(tl.float32))
            tl.atomic_add(OUT + b, cnt)
        i += TILE


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        n = x.numel()
        x_flat = x.reshape(-1)
        out = torch.zeros(self.bins, dtype=torch.float32, device=x.device)
        grid = (256,)
        _histc_kernel[grid](x_flat, out, n, self.min_bin, self.max_bin, BINS=self.bins, TILE=4096)
        return out
