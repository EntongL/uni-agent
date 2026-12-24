import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_max_scale_kernel(
    x_ptr,
    out_ptr,
    scaling_factor,
    C,
    H,
    W,
    BLK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    rowbase = (pid_b * C + pid_c) * H * W + pid_h * W
    rbase = rowbase
    h = pid_h

    i = 0
    while True:
        offs_w = i * BLK_W + tl.arange(0, BLK_W)
        wm = offs_w < W
        xv = tl.load(x_ptr + rbase + offs_w, mask=wm, other=0.0)
        trv = tl.where(offs_w <= h, xv, 0.0)
        mx = tl.maximum(xv, trv)
        tl.store(out_ptr + rbase + offs_w, mx * scaling_factor, mask=wm)
        i += 1
        if i * BLK_W >= W:
            break


class ModelNew(nn.Module):
    def __init__(self, in_channels, scaling_factor):
        super().__init__()
        self.in_channels = in_channels
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        BLK_W = 128
        grid = (B, C, H)
        _tril_max_scale_kernel[grid](
            x,
            out,
            self.scaling_factor,
            C,
            H,
            W,
            BLK_W=BLK_W,
        )
        return out
