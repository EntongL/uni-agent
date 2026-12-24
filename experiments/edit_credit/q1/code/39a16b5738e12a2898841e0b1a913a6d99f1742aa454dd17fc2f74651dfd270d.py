import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_histc_kernel(
    x_ptr,
    hist_ptr,
    N,
    clip_min,
    clip_max,
    bins,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program reduces a contiguous chunk of the flattened [N] tensor.
    # For every element we clip into [clip_min, clip_max], compute the
    # torch.histc bin index, and atomically add its one-hot contribution to
    # the shared histogram.  The whole clip + histc operator stays in Triton.
    start = tl.program_id(0) * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # torch.clip(x, min=clip_min, max=clip_max)
    xc = tl.minimum(tl.maximum(x, clip_min), clip_max)

    # torch.histc binning:
    #   idx = floor((xc - min) / (max - min) * bins)
    #   idx = min(idx, bins - 1)
    #   idx = max(idx, 0)
    #   count[idx] += 1
    width = (clip_max - clip_min) / bins
    idx = tl.floor((xc - clip_min) / width * bins).to(tl.int32)
    idx = tl.minimum(idx, bins - 1)
    idx = tl.maximum(idx, 0)
    idx = tl.where(mask, idx, 0)

    tl.atomic_add(hist_ptr + idx, 1)


class ModelNew(nn.Module):
    def __init__(self, clip_min, clip_max, bins):
        super().__init__()
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.bins = bins

    def forward(self, x):
        N = x.numel()
        bins = self.bins
        hist = torch.zeros((bins,), dtype=torch.float32, device=x.device)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _clip_histc_kernel[grid](
            x, hist, N,
            float(self.clip_min), float(self.clip_max), bins,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return hist
