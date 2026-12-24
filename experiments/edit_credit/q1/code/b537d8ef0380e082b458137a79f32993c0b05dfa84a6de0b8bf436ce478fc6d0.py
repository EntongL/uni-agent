import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _count_kernel(x_ptr, out_ptr, N, min_value, mask_value, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float('nan'))
    x = tl.maximum(x, min_value)
    sel = (x == mask_value)
    c = tl.sum(sel.to(tl.int32), axis=0)
    tl.store(out_ptr, c)


@triton.jit
def _gather_kernel(x_ptr, out_ptr, N, min_value, mask_value, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float('nan'))
    x = tl.maximum(x, min_value)
    sel = (x == mask_value)
    rank = tl.cumsum(sel.to(tl.int32), axis=0) - 1
    tl.store(out_ptr + rank, x, mask=sel)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        xdev = x.device
        count_t = torch.empty((), dtype=torch.int32, device=xdev)
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _count_kernel[grid](x, count_t, N, self.min_value, self.mask_value, BLOCK_SIZE=BLOCK)
        count = int(count_t.cpu().item())
        out = torch.empty((count,), dtype=x.dtype, device=xdev)
        if count > 0:
            _gather_kernel[grid](x, out, N, self.min_value, self.mask_value, BLOCK_SIZE=BLOCK)
        return out
