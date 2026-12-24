import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_histc_kernel(
    x_ptr,
    scratch_ptr,
    hist_ptr,
    N,
    clip_min,
    clip_max,
    bins,
    BLOCK_SIZE: tl.constexpr,
):
    # Single deterministic program (grid = (1,)).
    #
    # Phase A: loop over the flattened [N] tensor in BLOCK_SIZE tiles.  For
    # every element we clip into [clip_min, clip_max], compute the torch.histc
    # bin index, and scatter its one-hot count into a private scratch row via
    # a per-element scalar atomic_add.  The scratch row is owned by this one
    # program, so there is no cross-program read/write race.
    #
    # Phase B: serially sum the scratch rows into the final histogram.  The
    # whole clip + histc operator stays inside this single Triton kernel.
    width = (clip_max - clip_min) / bins

    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        # torch.clip(x, min=clip_min, max=clip_max)
        xc = tl.minimum(tl.maximum(x, clip_min), clip_max)
        # torch.histc binning:
        #   idx = floor((xc - min) / (max - min) * bins)
        #   idx = min(idx, bins - 1); idx = max(idx, 0)
        idx = tl.floor((xc - clip_min) / width * bins).to(tl.int32)
        idx = tl.minimum(idx, bins - 1)
        idx = tl.maximum(idx, 0)
        idx = tl.where(mask, idx, 0)
        # scatter each element's one-hot count into the private scratch row
        tl.atomic_add(scratch_ptr + idx, 1, mask=mask)

    # Phase B: sum the scratch rows into the final histogram.
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for b in range(0, bins, BLOCK_SIZE):
        boffs = b + tl.arange(0, BLOCK_SIZE)
        bmask = boffs < bins
        acc += tl.load(scratch_ptr + boffs, mask=bmask, other=0.0)
    tl.store(hist_ptr + tl.arange(0, BLOCK_SIZE), acc,
             mask=tl.arange(0, BLOCK_SIZE) < bins)


class ModelNew(nn.Module):
    def __init__(self, clip_min, clip_max, bins):
        super().__init__()
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.bins = bins

    def forward(self, x):
        N = x.numel()
        bins = self.bins
        dev = x.device
        scratch = torch.zeros((bins,), dtype=torch.float32, device=dev)
        hist = torch.zeros((bins,), dtype=torch.float32, device=dev)

        BLOCK_SIZE = 256
        _clip_histc_kernel[(1,)](
            x, scratch, hist, N,
            float(self.clip_min), float(self.clip_max), bins,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return hist
