import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    X, OUT,
    C, H, W,
    out_h, out_w,
    pw1, ph1,
    scaling,
    BLOCK_SIZE: tl.constexpr,
):
    pid0 = tl.program_id(0)
    c = tl.program_id(1)
    out_c = c * out_h * out_w
    in_c = c * H * W

    off = tl.arange(0, BLOCK_SIZE)
    lin = pid0 * BLOCK_SIZE + off

    wcol = lin % out_w
    row = lin // out_w

    i = row - ph1
    j = wcol - pw1
    in_idx = i * W + j
    in_ptr = in_c + in_idx
    valid = (i >= 0) & (i < H) & (j >= 0) & (j < W)

    val = tl.load(X + in_ptr, mask=valid, other=0.0)
    # pad (zero) -> deg2rad (x*pi/180) -> * scaling, matching reference op chain
    out = val * 0.017453292519943295 * scaling
    out_ptr = out_c + lin
    tl.store(OUT + out_ptr, out)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        B, C, H, W = x.shape
        out_h = H + self.pad_height_1 + self.pad_height_2
        out_w = W + self.pad_width_1 + self.pad_width_2
        out = torch.empty((B, C, out_h, out_w), device=x.device, dtype=x.dtype)
        per_c = out_h * out_w
        BLOCK_SIZE = 1024
        n0 = triton.cdiv(per_c, BLOCK_SIZE)
        _pad_deg2rad_kernel[(n0, B * C)](
            x, out,
            C, H, W,
            out_h, out_w,
            self.pad_width_1, self.pad_height_1,
            self.radian_scaling,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
