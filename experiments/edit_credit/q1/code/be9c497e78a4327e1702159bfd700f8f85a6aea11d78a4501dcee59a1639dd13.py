import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_eq_masked_fill_kernel(XP, YP, MASK_VAL, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(XP + offs, mask=mask)
    cx = tl.cos(x)
    eq = cx == MASK_VAL
    res = tl.where(eq, 0.0, cx)
    tl.store(YP + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, mask_value):
        super().__init__()
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        mask_value = self.mask_value
        # Python float / tensor scalar
        if torch.is_tensor(mask_value):
            mask_value = mask_value.item()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        n_blocks = triton.cdiv(n_elements, BLOCK_SIZE)
        _cos_eq_masked_fill_kernel[(n_blocks,)](
            x, y, float(mask_value), n_elements, BLOCK_SIZE=BLOCK_SIZE
        )
        return y
