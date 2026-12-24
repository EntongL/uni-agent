import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ms_clamp_min_masked_select_kernel(
    x_ptr,
    out_ptr,
    cnt_ptr,
    total,
    min_value,
    mask_value,
    BLOCK_SIZE: tl.constexpr,
):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    m = offs < total
    xv = tl.load(x_ptr + offs, mask=m, other=0.0)
    xv = tl.maximum(xv, min_value)
    is_mask = xv == mask_value
    c = tl.cumsum(is_mask.to(tl.int32), axis=0)
    prev = tl.load(cnt_ptr + base)
    dst = prev + c - 1
    tl.store(out_ptr + dst, xv, mask=is_mask)
    last = tl.load(cnt_ptr + base + BLOCK_SIZE - 1)
    cnt = tl.sum(is_mask.to(tl.int32), axis=0) + last
    tl.store(cnt_ptr + base + BLOCK_SIZE - 1, cnt)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        total = x.numel()
        if total == 0:
            return x.reshape(0)
        dtype = x.dtype
        out = torch.empty((0,), dtype=dtype, device=x.device)
        cnt = torch.zeros((total,), dtype=torch.int32, device=x.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _ms_clamp_min_masked_select_kernel[grid](
            x, out, cnt, total,
            self.min_value, self.mask_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        n = int(cnt[total - 1].item())
        return out[:n]
