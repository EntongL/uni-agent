import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select(x_ptr, min_value, mask_value, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=float('-inf'))
    x = tl.maximum(x, min_value)
    sel = (x == mask_value).to(tl.int32)
    rank = tl.cumsum(sel, 0) - sel
    tl.store(out_ptr + rank, x, mask=m & (sel == 1))


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        xf = x.reshape(-1)
        n = xf.numel()
        dev = x.device
        out = torch.empty(n, device=dev, dtype=x.dtype)
        if n == 0:
            return out
        _clamp_min_masked_select[(1,)](xf, self.min_value, self.mask_value, out, n, BLOCK_SIZE=triton.next_power_of_2(n))
        return out
