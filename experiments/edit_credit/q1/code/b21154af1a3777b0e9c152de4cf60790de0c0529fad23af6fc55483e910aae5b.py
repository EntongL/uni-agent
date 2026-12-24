import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_k(X, Y,
                   H_in, W_in, H_out, W_out,
                   pw1, pw2, ph1, ph2,
                   radian_scaling,
                   DEGREES_TO_RADIANS,
                   BLOCK_W: tl.constexpr):
    pid_bh = tl.program_id(0)   # b * H_out + out_h
    pid_w = tl.program_id(1)
    c = tl.program_id(2)

    b = pid_bh // H_out
    oh = pid_bh % H_out

    wi = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = wi < W_out

    # reflect mapping (height axis)
    src_h = oh - ph1
    if src_h < 0:
        src_h = -src_h - 1
    elif src_h >= H_in:
        src_h = 2 * (H_in - 1) - src_h

    # reflect mapping (width axis)
    sw = wi - pw1
    sw = tl.where(sw < 0, -sw - 1, sw)
    sw = tl.where(sw >= W_in, 2 * (W_in - 1) - sw, sw)

    base = ((b * 1 + c) * H_in + src_h) * W_in + sw
    x = tl.load(X + base, mask=mask)
    out = x * DEGREES_TO_RADIANS * radian_scaling
    optr = Y + ((b * 1 + c) * H_out + oh) * W_out + wi
    tl.store(optr, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        B, C, H_in, W_in = x.shape
        pw1, pw2 = self.pad_width_1, self.pad_width_2
        ph1, ph2 = self.pad_height_1, self.pad_height_2
        H_out = H_in + ph1 + ph2
        W_out = W_in + pw1 + pw2
        y = torch.empty((B, C, H_out, W_out), dtype=x.dtype, device=x.device)
        D2R = 0.017453292519943295
        BLOCK_W = 256
        grid = (B * H_out, triton.cdiv(W_out, BLOCK_W), C)
        _pad_deg2rad_k[grid](x, y,
                             H_in, W_in, H_out, W_out,
                             pw1, pw2, ph1, ph2,
                             self.radian_scaling,
                             D2R,
                             BLOCK_W=BLOCK_W)
        return y
