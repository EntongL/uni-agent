import torch
import torch.nn as nn
import triton
import triton.language as tl


_DEG2RAD = 0.0174532925199432957692369076848861271344287188854172545659790595


@triton.jit
def _diag_kernel(
    X, OUT,
    B, C, H, W,
    ph1, ph2, pw1, pw2,
    out_h, out_w,
    k, scaling, deg2rad,
):
    pid = tl.program_id(0)
    h = pid // out_w
    w = pid % out_w
    base = h * out_w + w
    sh = h - ph1
    sw = w - pw1
    in_src = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)
    out_ptr = OUT + base
    for c in tl.range(C):
        x_val = tl.load(X + c * H * W + sh * W + sw, mask=in_src, other=0.0)
        val = x_val * k
        # Diagnostic: encode received scalars at flat positions 0,1,2 (c==0).
        if base == 0:
            val = scaling * 1000.0
        elif base == 1:
            val = k * 1000.0
        elif base == 2:
            val = deg2rad * 1000.0
        tl.store(out_ptr + c * out_h * out_w, val)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling
        self._k = float(_DEG2RAD) * float(radian_scaling)

    def forward(self, x):
        B, C, H, W = x.shape
        out_h = H + self.pad_height_1 + self.pad_height_2
        out_w = W + self.pad_width_1 + self.pad_width_2
        out = torch.empty((B, C, out_h, out_w), device=x.device, dtype=x.dtype)
        grid = (B * out_h,)
        _diag_kernel[grid](
            x, out, B, C, H, W,
            self.pad_height_1, self.pad_height_2,
            self.pad_width_1, self.pad_width_2,
            out_h, out_w,
            self._k, float(self.radian_scaling), _DEG2RAD,
        )
        return out
