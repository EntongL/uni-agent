import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad0_deg2rad_k(X, Y,
                    H_in, W_in, H_out, W_out, C,
                    pw1, ph1,
                    radian_scaling,
                    DEGREES_TO_RADIANS,
                    BLOCK_W: tl.constexpr):
    pid_bh = tl.program_id(0)   # b * H_out + out_h
    pid_w = tl.program_id(1)
    c = tl.program_id(2)

    b = pid_bh // H_out
    oh = pid_bh % H_out

    wi = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    in_w = wi - pw1
    in_h = oh - ph1

    valid_w = (in_w >= 0) & (in_w < W_in)
    valid_h = (in_h >= 0) & (in_h < H_in)
    valid = valid_w & valid_h
    mask = wi < W_out

    # constant-0 pad: only read source where valid, else 0
    src_h = tl.where(valid_h, in_h, 0)
    src_w = tl.where(valid_w, in_w, 0)
    base = ((b * C + c) * H_in + src_h) * W_in + src_w
    x = tl.load(X + base, mask=valid, other=0.0)
    out = tl.where(valid, x, 0.0) * DEGREES_TO_RADIANS * radian_scaling
    optr = Y + ((b * C + c) * H_out + oh) * W_out + wi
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
        _pad0_deg2rad_k[grid](x, y,
                              H_in, W_in, H_out, W_out, C,
                              pw1, ph1,
                              self.radian_scaling,
                              D2R,
                              BLOCK_W=BLOCK_W)
        return y
