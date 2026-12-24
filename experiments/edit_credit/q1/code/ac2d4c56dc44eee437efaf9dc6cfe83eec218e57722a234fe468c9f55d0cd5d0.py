import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(X, OUT,
                  clip_min, clip_max,
                  bins, N,
                  BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, clip_min), clip_max)
    # torch.histc binning: bin = floor((x - min) / (max - min) * bins), clamped to [0, bins-1]
    # (x - min) >= 0 and (x - min) <= (max - min) after clip, so bin in [0, bins]
    bin_idx = ((x - clip_min) / (clip_max - clip_min) * bins).to(tl.int32)
    bin_idx = tl.minimum(bin_idx, bins - 1)
    tl.atomic_add(OUT + bin_idx, 1, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_min, clip_max, bins):
        super().__init__()
        self.clip_min = float(clip_min)
        self.clip_max = float(clip_max)
        self.bins = int(bins)

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.zeros(self.bins, dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _histc_kernel[grid](
            x, out,
            self.clip_min, self.clip_max,
            self.bins, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
