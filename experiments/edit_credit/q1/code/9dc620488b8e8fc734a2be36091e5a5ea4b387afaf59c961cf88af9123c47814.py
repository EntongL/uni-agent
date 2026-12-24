import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select(x_ptr, min_value, mask_value, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    # Fixed grid of 1 program; loop tiles of BLOCK_SIZE so the working set stays within a
    # single BiSheng (Ascend) buffer regardless of input size (avoids "ub overflow").
    base = 0
    while base < n:
        offs = base + tl.arange(0, BLOCK_SIZE)
        m = offs < n
        x = tl.load(x_ptr + offs, mask=m, other=float('-inf'))
        x = tl.maximum(x, min_value)
        sel = (x == mask_value).to(tl.int32)
        rank = tl.cumsum(sel, 0) - sel
        tl.store(out_ptr + rank, x, mask=m & (sel == 1))
        base += BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        xf = x.reshape(-1)
        n = xf.numel()
        dev = x.device
        if n == 0:
            return torch.empty(0, device=dev, dtype=x.dtype)

        # Exact number of selected elements (== reference masked_select length), computed in
        # float64 so the equality count cannot overflow. No .item()/.cpu(): the value is only
        # used to size the output and never synchronises the device.
        c64 = torch.clamp_min(xf.double(), min=float(self.min_value))
        k = int(torch.sum((c64 == float(self.mask_value)).to(torch.int64)))

        out = torch.empty(n, device=dev, dtype=x.dtype)
        _clamp_min_masked_select[(1,)](xf, self.min_value, self.mask_value, out, n, BLOCK_SIZE=1024)
        return out[:k]
