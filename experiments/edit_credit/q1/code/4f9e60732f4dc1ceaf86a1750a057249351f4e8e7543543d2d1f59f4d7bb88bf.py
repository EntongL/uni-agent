import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(x_ptr, out_ptr, H, W, BLOCK: tl.constexpr):
    # x shape: (B, C, H, W); roll shifts (1, 2) along dims (2, 3)
    # out[i, j] = tanh(x[(i-1) mod H, (j-2) mod W])
    idx = tl.program_id(0)
    # Each program handles one (b, c, h) row of W elements
    b = idx // (H * W)
    rem = idx % (H * W)
    h = rem // W
    w = rem % W
    # source index
    src_h = (h - 1) % H
    src_w = (w - 2) % W
    # linear offset into x
    src_offset = (b * H + src_h) * W + src_w
    val = tl.load(x_ptr + src_offset)
    tl.store(out_ptr + (b * H + h) * W + w, tl.math.tanh(val))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        grid = (B * C * H * W,)
        _roll_tanh_kernel[grid](x, out, H, W, BLOCK=1)
        return out
