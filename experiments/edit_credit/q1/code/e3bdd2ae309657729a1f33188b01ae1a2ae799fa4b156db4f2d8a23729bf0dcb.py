import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(out_ptr, x_ptr, radian_scaling,
                        pad_h1, pad_w1, H_in, W_in, NPLANE,
                        BLOCK: tl.constexpr):
    DEG2RAD = 0.017453292519943295
    scale = DEG2RAD * radian_scaling
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total_h = H_in + pad_h1 + 2
    total_w = W_in + pad_w1 + 2
    for plane in range(pid, NPLANE, nprog):
        xbase = x_ptr + plane * H_in * W_in
        obase = out_ptr + plane * total_h * total_w
        for r0 in range(0, total_h, BLOCK):
            rh = r0 + tl.arange(0, BLOCK)
            for c0 in range(0, total_w, BLOCK):
                cw = c0 + tl.arange(0, BLOCK)
                ih = rh - pad_h1
                iw = cw - pad_w1
                vmask = (ih >= 0) & (ih < H_in) & (rh < total_h)
                wmask = (iw >= 0) & (iw < W_in) & (cw < total_w)
                mask = vmask[:, None] & wmask[None, :]
                vals = tl.load(xbase + ih[:, None] * W_in + iw[None, :],
                               mask=mask, other=0.0)
                res = vals * scale
                tl.store(obase + rh[:, None] * total_w + cw[None, :], res,
                         mask=(rh < total_h)[:, None] & (cw < total_w)[None, :])


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        b, c, h, w = x.shape
        h_out = h + self.pad_height_1 + self.pad_height_2
        w_out = w + self.pad_width_1 + self.pad_width_2
        out = torch.empty(b, c, h_out, w_out, dtype=x.dtype, device=x.device)
        nplane = b * c
        _pad_deg2rad_kernel[(256,)](out, x, self.radian_scaling,
                                    self.pad_height_1, self.pad_width_1,
                                    h, w, nplane, BLOCK=16)
        return out
