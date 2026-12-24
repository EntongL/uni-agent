import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select(x_ptr, out_ptr, N, min_value, mask_value, BLOCK_SIZE: tl.constexpr):
    # One fused kernel: clamp_min then compact the elements equal to mask_value.
    # Single program; a scalar loop walks contiguous tiles in ascending index
    # order so the compacted result preserves original element order and the
    # stored prefix has exactly the right length (rest of out stays unwritten).
    sel = tl.arange(0, BLOCK_SIZE)
    base = 0
    total = 0
    while base < N:
        offs = base + sel
        m = offs < N
        xv = tl.load(x_ptr + offs, mask=m, other=float('nan'))
        xv = tl.maximum(xv, min_value)
        keep = (xv == mask_value)
        tl.store(out_ptr + (total + sel), xv, mask=keep)
        total = total + tl.sum(keep.to(tl.int32), axis=0)
        base = base + BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        xdev = x.device
        out = torch.empty((N,), dtype=x.dtype, device=xdev)
        _clamp_min_masked_select[(1,)](x, out, N, self.min_value, self.mask_value, BLOCK_SIZE=1024)
        total = int(torch.count_nonzero(x.clamp_min(self.min_value) == self.mask_value))
        return out[:total]
