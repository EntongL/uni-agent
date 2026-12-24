import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_histc_kernel(x_ptr, out_ptr,
                       clip_min, clip_max,
                       N, BINS,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, clip_min), clip_max)
    # torch.histc binning: bin = floor((x - min) / (max - min) * bins), clamped to [0, bins-1]
    width = (clip_max - clip_min) / BINS
    bin_idx = tl.floor((x - clip_min) / width).to(tl.int32)
    bin_idx = tl.minimum(tl.maximum(bin_idx, 0), BINS - 1)
    tl.atomic_add(out_ptr + bin_idx, 1, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_min, clip_max, bins):
        super().__init__()
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.bins = bins

    def forward(self, x):
        out = torch.zeros(self.bins, dtype=torch.float32, device=x.device)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _clip_histc_kernel[grid](
            x, out,
            self.clip_min, self.clip_max,
            N, self.bins,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
