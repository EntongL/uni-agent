import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(x_ptr, out_ptr, H, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    h = pid
    w_offsets = tl.arange(0, BLOCK)
    w_mask = w_offsets < W
    # roll along dim 2 (H) by 1: source h = (h - 1) % H
    src_h = (h - 1) % H
    # roll along dim 3 (W) by 2: source w = (w - 2) % W
    src_w = (w_offsets - 2) % W
    # x is 4D: (N, C, H, W), N=C=1
    vals = tl.load(x_ptr + src_h * W + src_w, mask=w_mask, other=0.0)
    result = tl.math.tanh(vals)
    tl.store(out_ptr + h * W + w_offsets, result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        # Each program handles one (n, c, h) row of W elements
        total_rows = N * C * H
        # Flatten n,c into the program id; handle via offset
        # For simplicity with N=C=1, but make general:
        # Use a 2D grid: (H, N*C)
        grid = (H, N * C)
        _roll_tanh_kernel_2d[(grid)](x, out, H, W, BLOCK=triton.next_power_of_2(W))
        return out


@triton.jit
def _roll_tanh_kernel_2d(x_ptr, out_ptr, H, W, BLOCK: tl.constexpr):
    h = tl.program_id(0)
    nc = tl.program_id(1)
    w_offsets = tl.arange(0, BLOCK)
    w_mask = w_offsets < W
    src_h = (h - 1) % H
    src_w = (w_offsets - 2) % W
    base = nc * H * W
    vals = tl.load(x_ptr + base + src_h * W + src_w, mask=w_mask, other=0.0)
    result = tl.math.tanh(vals)
    tl.store(out_ptr + base + h * W + w_offsets, result, mask=w_mask)
