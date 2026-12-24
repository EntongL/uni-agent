import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_histc_kernel(x_ptr, out_ptr, clip_min, clip_max, numel, bins: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < numel
    vals = tl.load(x_ptr + idx, mask=mask, other=0.0)
    vals = tl.minimum(tl.maximum(vals, clip_min), clip_max)
    bin_idx = tl.floor((vals - clip_min) / (clip_max - clip_min) * bins).to(tl.int32)
    bin_idx = tl.minimum(tl.maximum(bin_idx, 0), bins - 1)
    tl.atomic_add(out_ptr + bin_idx, 1.0, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_min, clip_max, bins):
        super().__init__()
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.bins = bins

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        out = torch.zeros(self.bins, dtype=torch.float32, device=x.device)
        BLOCK = 1024
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _clip_histc_kernel[grid](
            x, out, self.clip_min, self.clip_max, numel,
            bins=self.bins, BLOCK=BLOCK,
        )
        return out
