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
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    xc = tl.maximum(x, min_value)
    sel = (xc == mask_value) & mask
    cum = tl.cumsum(sel.to(tl.int32), axis=0)
    tl.store(out_ptr + cum - 1, xc, mask=sel)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        x = x.to(torch.float32)
        total = x.numel()

        xc = torch.clamp_min(x, min=self.min_value)
        sel_mask = xc == self.mask_value
        n = int(sel_mask.sum().item())
        out = torch.empty(n, dtype=x.dtype, device=x.device)

        if n > 0:
            BLOCK_SIZE = 256
            grid = (triton.cdiv(total, BLOCK_SIZE),)
            _clamp_min_masked_select_kernel[grid](
                x, out, total, self.min_value, self.mask_value, BLOCK_SIZE=BLOCK_SIZE
            )
        return out
