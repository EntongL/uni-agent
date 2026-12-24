import torch
import torch.nn as nn
import triton
import triton.language as tl


# torch.deg2rad(x) == x * (pi/180).  Reference computes deg2rad(x) * scaling.
# Fold both constants into a single scalar k = (pi/180) * scaling so the kernel
# takes exactly ONE float scalar argument (avoids any scalar-arg ambiguity on
# the NPU Triton build) and computes x * k.  Border (zero-pad) elements are
# 0.0 * k == 0.0 exactly, matching the reference's zero-padded border.
_DEG2RAD = 0.0174532925199432957692369076848861271344287188854172545659790595


@triton.jit
def _pad_deg2rad_kernel(
    X,
    OUT,
    B, C, H, W,
    ph1, ph2, pw1, pw2,
    out_h, out_w,
    k,
):
    pid = tl.program_id(0)
    h = pid // out_w
    w = pid % out_w
    base = h * out_w + w

    # Padded source row/col.  Values outside the source footprint are zero-pad.
    sh = h - ph1
    sw = w - pw1
    in_src = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)

    out_ptr = OUT + base
    for c in tl.range(C):
        x_val = tl.load(X + c * H * W + sh * W + sw, mask=in_src, other=0.0)
        tl.store(out_ptr + c * out_h * out_w, x_val * k)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling
        # Precompute the combined deg2rad*scaling constant once in Python.
        self._k = float(_DEG2RAD) * float(radian_scaling)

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
            self._k,
        )
        return out
