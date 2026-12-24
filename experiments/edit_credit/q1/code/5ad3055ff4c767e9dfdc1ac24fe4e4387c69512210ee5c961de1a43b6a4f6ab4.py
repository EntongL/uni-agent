import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(x_ptr, out_ptr, H, W):
    # x shape: (B, C, H, W); torch.roll(x, shifts=(1,2), dims=(2,3))
    # out[h, w] = tanh(x[(h - 1) mod H, (w - 2) mod W])
    idx = tl.program_id(0)
    b = idx // (H * W)
    rem = idx % (H * W)
    h = rem // W
    w = rem % W
    src_h = (h - 1) % H
    src_w = (w - 2) % W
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
        _roll_tanh_kernel[grid](x, out, H, W)
        return out
