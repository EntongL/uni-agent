import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_clamp_cat_kernel(
    x_ptr, out_ptr,
    C, split_size, min_value, max_value,
    TILE: tl.constexpr,
):
    # x / out are contiguous (B, C, H, W); HW = x.numel() // C.
    # Grid = (C, cdiv(HW, TILE)). Each program handles one output feature
    # channel c over a tile of spatial positions.
    # num_splits = C // split_size, so source channel for output c is
    #   src = (c % num_splits) * split_size + (c // num_splits)
    # which is exactly the channel whose clamped value maps to output c under
    # split->clamp->cat. Clamp is per-element, independent of position.
    c = tl.program_id(0)
    HW = x.numel() // C
    offs = tl.program_id(1) * TILE + tl.arange(0, TILE)
    mask = offs < HW

    num_splits = C // split_size
    src = (c % num_splits) * split_size + (c // num_splits)

    xoff = src * HW + offs
    xval = tl.load(x_ptr + xoff, mask=mask)
    xval = tl.maximum(xval, min_value)
    xval = tl.minimum(xval, max_value)
    tl.store(out_ptr + c * HW + offs, xval, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, split_size, num_splits, min_value, max_value):
        super().__init__()
        self.input_size = input_size
        self.split_size = split_size
        self.num_splits = num_splits
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        TILE = 256
        grid = (C, triton.cdiv(HW, TILE))
        _split_clamp_cat_kernel[grid](
            x, out,
            C, self.split_size,
            self.min_value, self.max_value,
            TILE=TILE,
        )
        return out
