import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(
    X, OUT,
    B, C, H, W,
    H2, W2,
    min_val, max_val,
    pad_left, pad_top,
    pad_value,
    BLOCK: tl.constexpr,
):
    # one program per (b, c, h2); tile over the padded width axis
    b = tl.program_id(0)
    c = tl.program_id(1)
    h2 = tl.program_id(2)

    w2 = tl.arange(0, BLOCK)
    wmask = w2 < W2

    src_h = h2 - pad_top
    src_w = w2 - pad_left
    valid = wmask & (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)

    # x is contiguous (B, C, H, W)
    in_off = ((b * C + c) * H + src_h) * W + src_w
    xv = tl.load(X + in_off, mask=valid, other=0.0)
    xv = tl.maximum(xv, min_val)
    xv = tl.minimum(xv, max_val)
    val = tl.where(valid, xv, pad_value)

    out_off = ((b * C + c) * H2 + h2) * W2 + w2
    tl.store(OUT + out_off, val, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        self.pad_left = int(pad_size[0])
        self.pad_right = int(pad_size[1])
        self.pad_top = int(pad_size[2])
        self.pad_bottom = int(pad_size[3])
        self.padding_value = float(padding_value)

    def forward(self, x):
        B, C, H, W = x.shape
        H2 = H + self.pad_top + self.pad_bottom
        W2 = W + self.pad_left + self.pad_right
        out = torch.empty((B, C, H2, W2), dtype=x.dtype, device=x.device)
        BLOCK = 64
        grid = (B, C, H2)
        _clamp_pad2d_kernel[grid](
            x, out,
            B, C, H, W,
            H2, W2,
            self.min_val, self.max_val,
            self.pad_left, self.pad_top,
            self.padding_value,
            BLOCK=BLOCK,
        )
        return out
