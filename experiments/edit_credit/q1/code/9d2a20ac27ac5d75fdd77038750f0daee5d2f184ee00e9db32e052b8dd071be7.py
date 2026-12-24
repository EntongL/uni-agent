import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _constant_pad2d_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    out_h, out_w,
    pad_top, pad_left,
    BLOCK: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    h = tl.program_id(2)
    w = tl.program_id(3)

    # output coordinates
    oh = h
    ow = w
    # map to input coordinates
    ih = oh - pad_top
    iw = ow - pad_left

    in_bounds = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    x_idx = ((n * C + c) * H + ih) * W + iw
    val = tl.load(x_ptr + x_idx, mask=in_bounds, other=0.0)

    out_idx = ((n * C + c) * out_h + oh) * out_w + ow
    tl.store(out_ptr + out_idx, val)


class ModelNew(nn.Module):
    def __init__(self, pad_size):
        super().__init__()
        self.pad_top, self.pad_bottom, self.pad_left, self.pad_right = pad_size

    def forward(self, x):
        N, C, H, W = x.shape
        out_h = H + self.pad_top + self.pad_bottom
        out_w = W + self.pad_left + self.pad_right
        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)
        grid = (N, C, out_h, out_w)
        _constant_pad2d_kernel[grid](
            x, out,
            N, C, H, W,
            out_h, out_w,
            self.pad_top, self.pad_left,
            BLOCK=1,
        )
        return out
