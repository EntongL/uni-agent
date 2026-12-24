import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- Triton elementwise kernel: fused pad + deg2rad + radian_scaling --------
# The reference does:
#   x = F.pad(x, (pad_width_1, pad_width_2, pad_height_1, pad_height_2))
#   x = torch.deg2rad(x)            # x * (pi / 180)
#   x = x * radian_scaling
# Pad (constant 0) is folded into masked loads: padded positions read as 0.
# deg2rad is implemented as (x * pi) / 180.  x*pi is a single multiply, and the
# subsequent divide by the integer 180 uses integer arithmetic (exactly pi/180).
@triton.jit
def _pad_deg2rad_scale_kernel(
    X_ptr, O_ptr,
    n, c, h_in, w_in,
    h_out, w_out,
    pw1, pw2, ph1, ph2,
    radian_scaling,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = n * c * h_out * w_out

    mask = offs < total
    o_w = offs % w_out
    o_h = (offs // w_out) % h_out
    o_c = (offs // (w_out * h_out)) % c
    o_n = offs // (w_out * h_out * c)

    in_w = o_w - pw1
    in_h = o_h - ph1
    valid = (in_w >= 0) & (in_w < w_in) & (in_h >= 0) & (in_h < h_in)

    # Padded (invalid) positions read as 0.
    src_off = ((o_n * c + o_c) * h_in + in_h) * w_in + in_w
    x = tl.load(X_ptr + src_off, mask=mask & valid, other=0.0)

    # deg2rad: (x * pi) / 180, then radian_scaling.
    y = (x * 3.14159265358979323846) / 180.0
    y = y * radian_scaling

    tl.store(O_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        n, c, h_in, w_in = x.shape
        pw1 = self.pad_width_1
        pw2 = self.pad_width_2
        ph1 = self.pad_height_1
        ph2 = self.pad_height_2
        w_out = w_in + pw1 + pw2
        h_out = h_in + ph1 + ph2
        total = n * c * h_out * w_out

        o = torch.empty((n, c, h_out, w_out), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_deg2rad_scale_kernel[grid](
            x, o,
            n, c, h_in, w_in,
            h_out, w_out,
            pw1, pw2, ph1, ph2,
            self.radian_scaling,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return o
