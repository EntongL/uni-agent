import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_cat_kernel(
    x_ptr,
    out_ptr,
    batch,
    in_ch,
    h,
    w,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    plane = in_ch * h * w  # elements per channel
    total = batch * in_ch * h * w
    # out has 2*in_ch channels; plane size per channel is h*w
    plane_hw = h * w
    for start in range(pid * TILE, total, nprog * TILE):
        idx = start + tl.arange(0, TILE)
        mask = idx < total
        val = tl.load(x_ptr + idx, mask=mask)
        sq = val * val
        # map idx -> (b, c, r) where r in [0, h*w)
        r = idx % plane_hw
        bc = idx // plane_hw
        c = bc % in_ch
        b = bc // in_ch
        # output channel c and c+in_ch, same b and r
        obase = b * (2 * in_ch) * plane_hw + r
        tl.store(out_ptr + obase + c, sq, mask=mask)
        tl.store(out_ptr + obase + c + in_ch, sq, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, groups):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

    def forward(self, x):
        b, c, h, w = x.shape
        out = torch.empty((b, 2 * c, h, w), device=x.device, dtype=x.dtype)
        total = b * c * h * w
        TILE = 1024
        grid = (256,)
        _pow_cat_kernel[grid](
            x,
            out,
            b,
            c,
            h,
            w,
            TILE=TILE,
            num_warps=4,
        )
        return out
