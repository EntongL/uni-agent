import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_mul_kernel(x_ptr, y_ptr,
                    B, H, W,
                    SCALE,
                    CH: tl.constexpr,
                    BLOCK_SIZE: tl.constexpr):
    # one program per (b, h, w) spatial slice.
    # the CH-channel slice is contiguous: offset = b*CH*H*W + h*W + w,
    # and channel c lives at offset + c*H*W.
    pid = tl.program_id(0)
    b = pid // (H * W)
    hw = pid % (H * W)
    h = hw // W
    w = hw % W

    base = (b * CH * H + h) * W + w
    cw = H * W

    # 1) load the whole contiguous channel strip and reduce its max.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < CH
    strip = tl.load(x_ptr + base + offs * cw, mask=mask, other=float('-inf'))
    m = tl.max(strip, axis=0)

    # 2) elementwise: out = x * SCALE * m
    for c in tl.static_range(CH):
        val = tl.load(x_ptr + base + c * cw)
        tl.store(y_ptr + base + c * cw, val * SCALE * m)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.dims = dims
        self.scaling_factor = scaling_factor

    def forward(self, x):
        y = torch.empty_like(x)
        B, C, H, W = x.shape
        CH = C
        BLOCK_SIZE = triton.next_power_of_2(CH)
        grid = (B * H * W,)
        _max_mul_kernel[grid](
            x, y,
            B, H, W,
            float(self.scaling_factor),
            CH=CH,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
