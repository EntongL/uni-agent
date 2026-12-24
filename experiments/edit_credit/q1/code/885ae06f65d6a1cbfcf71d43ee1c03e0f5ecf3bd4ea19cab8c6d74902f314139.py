import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_maximum_kernel(x_ptr, y_ptr, out_ptr,
                                      C, C2, H, W,
                                      R, DIM: tl.constexpr,
                                      BLOCK: tl.constexpr):
    r = tl.program_id(0)

    if DIM == 0:
        b = r // C2
        c2 = r % C2
        c = c2 // R
        x_base = x_ptr + b * (C * H * W) + c * (H * W)
        y_base = y_ptr + b * (C2 * H * W) + c2 * (H * W)
        out_base = out_ptr + b * (C2 * H * W) + c2 * (H * W)
        for start in range(0, H * W, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < (H * W)
            xv = tl.load(x_base + offs, mask=mask)
            yv = tl.load(y_base + offs, mask=mask)
            tl.store(out_base + offs, tl.maximum(xv, yv), mask=mask)
    elif DIM == 1:
        b = r // C2
        c2 = r % C2
        c = c2 // R
        x_base = x_ptr + b * (C * H * W) + c * (H * W)
        y_base = y_ptr + b * (C2 * H * W) + c2 * (H * W)
        out_base = out_ptr + b * (C2 * H * W) + c2 * (H * W)
        for hw in range(0, H * W):
            offs = tl.arange(0, BLOCK)
            mask = offs < W
            xv = tl.load(x_base + hw + offs, mask=mask)
            yv = tl.load(y_base + hw + offs, mask=mask)
            tl.store(out_base + hw + offs, tl.maximum(xv, yv), mask=mask)
    elif DIM == 2:
        b = r // C2
        c2 = r % C2
        c = c2 // R
        x_base = x_ptr + b * (C * H * W) + c * (H * W)
        y_base = y_ptr + b * (C2 * H * W) + c2 * (H * W)
        out_base = out_ptr + b * (C2 * H * W) + c2 * (H * W)
        for hw in range(0, H * W):
            offs = tl.arange(0, BLOCK)
            mask = offs < W
            xv = tl.load(x_base + offs * W + hw, mask=mask)
            yv = tl.load(y_base + offs * W + hw, mask=mask)
            tl.store(out_base + offs * W + hw, tl.maximum(xv, yv), mask=mask)
    else:
        b = r // C2
        c2 = r % C2
        c = c2 // R
        x_base = x_ptr + b * (C * H * W) + c * (H * W)
        y_base = y_ptr + b * (C2 * H * W) + c2 * (H * W)
        out_base = out_ptr + b * (C2 * H * W) + c2 * (H * W)
        for hw in range(0, H * W):
            offs = tl.arange(0, BLOCK)
            mask = offs < W
            xv = tl.load(x_base + hw + offs, mask=mask)
            yv = tl.load(y_base + hw + offs, mask=mask)
            tl.store(out_base + hw + offs, tl.maximum(xv, yv), mask=mask)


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
            grid = (B * C2,)
            BLOCK = max(16, triton.next_power_of_2(H * W))
        else:
            grid = (B * C2,)
            BLOCK = max(16, triton.next_power_of_2(W))

        _repeat_interleave_maximum_kernel[grid](
            x, y, out, C, C2, H, W, R, DIM, BLOCK=BLOCK)
        return out
