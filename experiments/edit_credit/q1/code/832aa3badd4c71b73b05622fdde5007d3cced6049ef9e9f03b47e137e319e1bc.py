import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_histc_partial_kernel(
    x_ptr,
    partial_ptr,
    N,
    clip_min,
    clip_max,
    bins,
    BLOCK_SIZE: tl.constexpr,
):
    # Phase 1: each program reduces a contiguous chunk of the flattened [N]
    # tensor into its OWN row of the partial histogram (no cross-program
    # atomics, so no read/write race).  For every element we clip into
    # [clip_min, clip_max], compute the torch.histc bin index, and add its
    # one-hot contribution to this program's private row.
    pid = tl.program_id(0)
    start = pid * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # torch.clip(x, min=clip_min, max=clip_max)
    xc = tl.minimum(tl.maximum(x, clip_min), clip_max)

    # torch.histc binning:
    #   idx = floor((xc - min) / (max - min) * bins)
    #   idx = min(idx, bins - 1); idx = max(idx, 0)
    width = (clip_max - clip_min) / bins
    idx = tl.floor((xc - clip_min) / width * bins).to(tl.int32)
    idx = tl.minimum(idx, bins - 1)
    idx = tl.maximum(idx, 0)
    idx = tl.where(mask, idx, 0)

    # one-hot per element, summed over the chunk -> this program's partial row
    onehot = (tl.arange(0, BLOCK_SIZE)[:, None] == idx[None, :]).to(tl.float32)
    partial = tl.sum(onehot, axis=0)
    tl.store(partial_ptr + pid * bins + tl.arange(0, BLOCK_SIZE),
             partial, mask=tl.arange(0, BLOCK_SIZE) < bins)


@triton.jit
def _clip_histc_combine_kernel(
    partial_ptr,
    hist_ptr,
    P,
    bins,
    BLOCK_SIZE: tl.constexpr,
):
    # Phase 2: serially sum the P partial rows into the final histogram.
    # A single program owns the whole output, so there is no cross-program
    # read/write race.
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for p in range(P):
        row = tl.load(partial_ptr + p * bins + tl.arange(0, BLOCK_SIZE),
                      mask=tl.arange(0, BLOCK_SIZE) < bins, other=0.0)
        acc += row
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

        BLOCK_SIZE = 256
        P = triton.cdiv(N, BLOCK_SIZE)
        partial = torch.zeros((P, bins), dtype=torch.float32, device=dev)
        hist = torch.zeros((bins,), dtype=torch.float32, device=dev)

        _clip_histc_partial_kernel[(P,)](
            x, partial, N,
            float(self.clip_min), float(self.clip_max), bins,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        _clip_histc_combine_kernel[(1,)](
            partial, hist, P, bins,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return hist
