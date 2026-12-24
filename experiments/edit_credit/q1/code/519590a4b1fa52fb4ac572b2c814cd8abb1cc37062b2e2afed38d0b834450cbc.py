import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_histc_kernel(x_ptr, out_ptr, clip_min, clip_max, bins, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # local histogram accumulation
    hist = tl.zeros((bins,), dtype=tl.float32)
    offset = pid * BLOCK
    # loop over tiles assigned to this program
    while offset < numel:
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < numel
        vals = tl.load(x_ptr + idx, mask=mask, other=0.0)
        vals = tl.minimum(tl.maximum(vals, clip_min), clip_max)
        # bin index: floor((v - min) / (max - min) * bins), clamp to [0, bins-1]
        bin_idx = tl.floor((vals - clip_min) / (clip_max - clip_min) * bins).to(tl.int32)
        bin_idx = tl.minimum(tl.maximum(bin_idx, 0), bins - 1)
        # accumulate into local hist via one-hot scatter
        one_hot = tl.zeros((BLOCK, bins), dtype=tl.float32)
        one_hot = tl.where(tl.arange(0, bins)[None, :] == bin_idx[:, None], 1.0, 0.0)
        hist += tl.sum(one_hot, axis=0)
        offset += tl.num_programs(0) * BLOCK
    # atomic add to global output
    tl.atomic_add(out_ptr + tl.arange(0, bins), hist)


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
        grid = (256,)
        _clip_histc_kernel[grid](
            x, out, self.clip_min, self.clip_max, self.bins, numel,
            BLOCK=BLOCK,
        )
        return out
