import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_maximum_kernel(x_ptr, y_ptr, out_ptr,
                                      C, C2, H, W,
                                      R, DIM,
                                      BLOCK: tl.constexpr):
    row = tl.program_id(0)

    x_base = x_ptr + row * (C * H * W)
    y_base = y_ptr + row * (C2 * H * W)
    out_base = out_ptr + row * (C2 * H * W)

    h = row // W
    w = row % W
    hw = h * W + w

    if DIM == 0:
        for c2 in range(0, C2):
            c = c2 // R
            offs = hw + tl.arange(0, BLOCK)
            mask = offs < (H * W)
            xv = tl.load(x_base + c * (H * W) + offs, mask=mask)
            yv = tl.load(y_base + c2 * (H * W) + offs, mask=mask)
            tl.store(out_base + c2 * (H * W) + offs, tl.maximum(xv, yv), mask=mask)
    elif DIM == 1:
        for c2 in range(0, C2):
            c = c2 // R
            offs = tl.arange(0, BLOCK)
            mask = offs < W
            xv = tl.load(x_base + c * (H * W) + hw + offs, mask=mask)
            yv = tl.load(y_base + c2 * (H * W) + hw + offs, mask=mask)
            tl.store(out_base + c2 * (H * W) + hw + offs, tl.maximum(xv, yv), mask=mask)
    elif DIM == 2:
        for c2 in range(0, C2):
            c = c2 // R
            offs = tl.arange(0, BLOCK)
            mask = offs < W
            xv = tl.load(x_base + c * (H * W) + offs * W + w, mask=mask)
            yv = tl.load(y_base + c2 * (H * W) + offs * W + w, mask=mask)
            tl.store(out_base + c2 * (H * W) + offs * W + w, tl.maximum(xv, yv), mask=mask)
    else:
        for c2 in range(0, C2):
            c = c2 // R
            offs = tl.arange(0, BLOCK)
            mask = offs < W
            xv = tl.load(x_base + c * (H * W) + h * W + offs, mask=mask)
            yv = tl.load(y_base + c2 * (H * W) + h * W + offs, mask=mask)
            tl.store(out_base + c2 * (H * W) + h * W + offs, tl.maximum(xv, yv), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times, dim):
        super().__init__()
        self.repeat_times = repeat_times
        self.dim = dim

    def forward(self, x, y):
        B, C, H, W = x.shape
        R = self.repeat_times
        DIM = self.dim
        C2 = C * R
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty((B, C2, H, W), device=x.device, dtype=x.dtype)

        if DIM == 0:
            HW = H * W
            row = B * C2
            BLOCK = max(16, triton.next_power_of_2(HW))
            grid = (row,)
        else:
            row = B * C2 * H
            BLOCK = max(16, triton.next_power_of_2(W))
            grid = (row,)

        _repeat_interleave_maximum_kernel[grid](
            x, y, out, C, C2, H, W, R, DIM, BLOCK=BLOCK)
        return out
