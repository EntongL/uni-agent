import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(
    x_ptr,
    out_ptr,
    total,
    min_value,
    mask_value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=float("inf"))
    x = tl.maximum(x, min_value)
    sel = (x == mask_value).to(tl.int32)
    c = tl.cumsum(sel, 0)
    tl.store(out_ptr + c - 1, x, mask=sel == 1)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        total = x.numel()
        out = torch.empty_like(x)
        if total == 0:
            return out
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _clamp_min_masked_select_kernel[grid](
            x,
            out,
            total,
            self.min_value,
            self.mask_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
