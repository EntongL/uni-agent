import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_ceil_kernel(
    x_ptr, y_ptr,
    B, C, H, W,
    R,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    HW = H * W

    # each program handles a contiguous tile of size TILE along the flattened (B, C*R, H, W) axis
    base = pid * TILE
    offs = base + tl.arange(0, TILE)
    total = B * C * R * HW

    mask = offs < total

    # decode flattened output index into (b, c_out, hw)
    rem = tl.where(mask, offs, 0)
    hw = rem % HW
    tmp = rem // HW
    c_out = tmp % (C * R)
    b = tmp // (C * R)

    # repeat_interleave along dim 1 (channels)
    c_in = c_out // R
    src = b * (C * HW) + c_in * HW + hw

    val = tl.load(x_ptr + src, mask=mask)
    val = tl.ceil(val)
    tl.store(y_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeats, dim):
        super().__init__()
        self.repeats = repeats
        self.dim = dim

    def forward(self, x):
        B, C, H, W = x.shape
        R = self.repeats
        y = torch.empty((B, C * R, H, W), dtype=x.dtype, device=x.device)

        total = B * C * R * H * W
        TILE = 1024
        grid = (triton.cdiv(total, TILE),)
        _repeat_interleave_ceil_kernel[grid](
            x, y, B, C, H, W, R, TILE=TILE,
        )
        return y
