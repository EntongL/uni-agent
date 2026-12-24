import torch
import torch.nn as nn
import triton
import triton.language as tl


# torch.deg2rad(x) == x * (pi / 180) == x * (2*pi/360).  Use the exact same
# double-precision constant torch uses so that in-place scaling matches the
# reference bit-for-bit for interior (padded-source) elements.
_DEG2RAD = 0.0174532925199432957692369076848861271344287188854172545659790595


@triton.jit
def _pad_deg2rad_kernel(
    X,
    OUT,
    B, C, H, W,
    ph1, ph2, pw1, pw2,
    out_h, out_w,
    deg2rad,
    scaling,
):
    pid = tl.program_id(0)
    h = pid // out_w
    w = pid % out_w
    base = h * out_w + w

    # Padded source row/col.  Values outside the source footprint are zero-pad.
    sh = h - ph1
    sw = w - pw1
    in_src = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)

    # deg2rad(x) * scaling, computed with torch's double-precision constant.
    # For the zero-pad border this is 0 * k == 0.0 exactly, so a single scalar
    # store gives exactly the reference value on both interior and border.
    out_ptr = OUT + base
    for c in tl.range(C):
        x_val = tl.load(X + c * H * W + sh * W + sw, mask=in_src, other=0.0)
        y = (x_val * deg2rad) * scaling
        tl.store(out_ptr + c * out_h * out_w, y)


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

        n_rows = B * out_h
        grid = (n_rows,)
        _pad_deg2rad_kernel[grid](
            x, out,
            B, C, H, W,
            self.pad_height_1, self.pad_height_2,
            self.pad_width_1, self.pad_width_2,
            out_h, out_w,
            _DEG2RAD,
            self.radian_scaling,
        )
        return out
