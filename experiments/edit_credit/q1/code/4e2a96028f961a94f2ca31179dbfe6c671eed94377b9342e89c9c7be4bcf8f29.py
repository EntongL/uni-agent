import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_histc_kernel(x_ptr, out_ptr, clip_min, clip_max, numel,
                       bins: tl.constexpr, BLOCK: tl.constexpr):
    hist = tl.zeros((bins,), dtype=tl.int32)
    for off in range(0, numel, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < numel
        vals = tl.load(x_ptr + idx, mask=mask, other=0.0)
        vals = tl.minimum(tl.maximum(vals, clip_min), clip_max)
        scaled = (vals - clip_min) / (clip_max - clip_min) * bins
        bin_idx = tl.minimum(tl.floor(scaled).to(tl.int32), bins - 1)
        bin_idx = tl.maximum(bin_idx, 0)
        onehot = tl.where(tl.arange(0, bins)[None, :] == bin_idx[:, None], 1, 0)
        hist += tl.sum(onehot, axis=0)
    tl.store(out_ptr + tl.arange(0, bins), hist.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, clip_min, clip_max, bins):
        super().__init__()
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.bins = bins

    def forward(self, x):
        out = torch.empty((self.bins,), dtype=torch.float32, device=x.device)
        numel = x.numel()
        BLOCK = 1024
        _clip_histc_kernel[(1,)](
            x, out, self.clip_min, self.clip_max, numel,
            bins=self.bins, BLOCK=BLOCK,
        )
        return out
