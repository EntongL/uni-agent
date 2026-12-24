import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    x_ptr, out_ptr,
    N, C, H, W,           # source (unpadded) dims
    outH, outW,           # padded dims
    pw1, pw2, ph1, ph2,
    radian_scaling,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    total = N * C * outH * outW
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    ow = offs % outW
    t1 = offs // outW
    oh = t1 % outH
    t2 = t1 // outH
    c = t2 % C
    n = t2 // C

    # map padded -> source, clamp so out-of-range reads are masked (constant-0 pad)
    sh = oh - ph1
    sw = ow - pw1
    valid = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)

    src_off = (((n * C + c) * H + tl.maximum(sh, 0)) * W + tl.maximum(sw, 0))
    x = tl.load(x_ptr + src_off, mask=mask & valid, other=0.0)

    # torch.deg2rad(x) = x * (pi / 180); then * radian_scaling
    x = x * (0.017453292519943295779513082322836 * radian_scaling)

    out_off = offs
    tl.store(out_ptr + out_off, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        N, C, H, W = x.shape
        pw1 = self.pad_width_1
        pw2 = self.pad_width_2
        ph1 = self.pad_height_1
        ph2 = self.pad_height_2
        outW = W + pw1 + pw2
        outH = H + ph1 + ph2

        out = torch.empty((N, C, outH, outW), device=x.device, dtype=x.dtype)
        total = N * C * outH * outW

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_deg2rad_kernel[grid](
            x, out,
            N, C, H, W,
            outH, outW,
            pw1, pw2, ph1, ph2,
            self.radian_scaling,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
