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
    pid_wb = tl.program_id(3)

    offs_w = pid_wb * BLK_W + tl.arange(0, BLK_W)
    w_mask = offs_w < W
    h = pid_h
    base = ((pid_b * C + pid_c) * H + h) * W
    ptrs = x_ptr + (base + offs_w)
    xv = tl.load(ptrs, mask=w_mask, other=0.0)
    trv = tl.where(offs_w <= h, xv, 0.0)
    mx = tl.maximum(xv, trv)
    res = mx * scaling_factor
    tl.store(out_ptr + (base + offs_w), res, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, scaling_factor):
        super().__init__()
        self.in_channels = in_channels
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        BLK_W = 256
        wprg = triton.cdiv(W, BLK_W)
        grid = (B, C, H, wprg)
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
