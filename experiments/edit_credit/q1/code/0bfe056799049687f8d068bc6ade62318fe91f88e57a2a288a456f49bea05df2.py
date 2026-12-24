import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(
    x_ptr,            # source tensor (any rank, contiguous)
    sel_ptr,          # selected-element stream (1-D)
    cnt_ptr,          # running count / total (scalar, 1 int32)
    numel,            # total number of elements (int)
    min_value,        # float scalar for clamp_min
    mask_value,       # float scalar compared against the clamped value
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < numel
    x = tl.load(x_ptr + offs, mask=m, other=0.0)
    # clamp_min(x, min_value)
    c = tl.maximum(x, min_value)
    # reference computes the mask on the CLAMPED tensor: (c == mask_value)
    sel = (c == mask_value) & m
    # per-element scalar atomic on the 1-D int32 counter (broadcast 0)
    zero = tl.full((BLOCK_SIZE,), 0, tl.int32)
    cnt = tl.atomic_add(cnt_ptr + zero, 1, mask=sel)
    tl.store(sel_ptr + cnt, c, mask=sel)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        device = x.device
        numel = x.numel()
        xflat = x.contiguous().view(-1)
        # Upper bound on number of selected elements == total element count.
        sel = torch.empty((numel,), device=device, dtype=x.dtype)
        cnt = torch.zeros((1,), device=device, dtype=torch.int32)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _clamp_min_masked_select_kernel[grid](
            xflat, sel, cnt, numel, self.min_value, self.mask_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        n = int(cnt.item())
        return sel[:n]
