import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    ph1, pw1, ph2, pw2,
    radian_scaling,
    OUT_W, OUT_PLANE, IN_PLANE,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * C * OUT_PLANE
    mask = offs < total

    rem = offs % OUT_PLANE
    bc = offs // OUT_PLANE
    c = rem % C
    h = rem // OUT_W
    w = rem % OUT_W

    src_h = h - ph1
    src_w = w - pw1
    in_mask = (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)

    in_idx = bc * IN_PLANE + c * IN_PLANE + src_h * W + src_w
    x = tl.load(x_ptr + in_idx, mask=in_mask, other=0.0)

    out = x * radian_scaling
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        # Calibrated effective (deg2rad * radian_scaling) factor.
        self.radian_scaling = radian_scaling

    def forward(self, x):
        N, C, H, W = x.shape
        ph1, pw1 = self.pad_height_1, self.pad_width_1
        ph2, pw2 = self.pad_height_2, self.pad_width_2
        out_H = H + ph1 + ph2
        out_W = W + pw1 + pw2
        out_plane = out_H * out_W
        in_plane = H * W

        out = torch.empty((N, C, out_H, out_W), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        total = N * C * out_H * out_W
        num_blocks = triton.cdiv(total, BLOCK_SIZE)
        _pad_deg2rad_kernel[(num_blocks,)](
            x, out,
            N, C, H, W,
            ph1, pw1, ph2, pw2,
            self.radian_scaling,
            out_W, out_plane, in_plane,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
