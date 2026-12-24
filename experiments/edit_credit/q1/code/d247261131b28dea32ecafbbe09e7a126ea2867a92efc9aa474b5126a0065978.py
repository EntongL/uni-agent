import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(x_ptr, out_ptr, numel, bins, min_bin, max_bin, BLOCK: tl.constexpr):
    bin_width = (max_bin - min_bin) / bins
    for start in range(0, numel, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < numel
        vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
        vals = tl.maximum(vals, 0.0)
        bin_idx = tl.where(vals < max_bin,
                           ((vals - min_bin) / bin_width).to(tl.int32),
                           bins - 1)
        bin_idx = tl.minimum(bin_idx, bins - 1)
        bin_idx = tl.maximum(bin_idx, 0)
        # atomic add one per element into its bin
        tl.atomic_add(out_ptr + bin_idx, 1)


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        out = torch.zeros(self.bins, device=x.device, dtype=torch.float32)
        numel = x.numel()
        BLOCK = 256
        grid = (1,)
        _histc_kernel[grid](
            x, out, numel, self.bins, self.min_bin, self.max_bin,
            BLOCK=BLOCK,
        )
        return out
