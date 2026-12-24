import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_nearest_kernel(X, OUT, B, C, H, W, sf, W2,
                             BL: tl.constexpr, BW: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_w = tl.program_id(2)

    b = pid_bh // H
    h = pid_bh % H

    ow0 = pid_w * BW
    ow = ow0 + tl.arange(0, BW)
    l = tl.arange(0, BL)

    # nearest source index: rank-2 [BL, BW]
    w_src = (ow0 + l[:, None]) // sf
    m2 = (w_src < W) & (ow < W2)[None, :]

    x_ptrs = X + b * (C * H * W) + pid_c * (H * W) + h * W + w_src
    x = tl.load(x_ptrs, mask=m2, other=0.0)

    out_off = b * (C * H * W) + pid_c * (H * W) + (h * sf + l[:, None]) * W + ow[None, :]
    tl.store(OUT + out_off, tl.where(m2, -x, 0.0), mask=(ow < W2)[None, :])


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        B, C, H, W = x.shape
        sf = self.scale_factor
        H2 = H * sf
        W2 = W * sf
        out = torch.empty((B, C, H2, W2), dtype=x.dtype, device=x.device)

        BL = triton.next_power_of_2(sf)
        BW = triton.next_power_of_2(W)

        grid = (C, B * H, W2 // BW)
        _upsample_nearest_kernel[grid](x, out, B, C, H, W, sf, W2, BL=BL, BW=BW)
        return out
