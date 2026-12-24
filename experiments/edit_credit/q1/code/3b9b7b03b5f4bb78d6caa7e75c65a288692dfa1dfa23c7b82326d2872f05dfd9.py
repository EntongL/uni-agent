import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_maximum_kernel(x_ptr, y_ptr, out_ptr,
                                      C, C2, H, W, R,
                                      HW, HW_R,
                                      DIM: tl.constexpr,
                                      BLOCK: tl.constexpr):
    # Grid axis 0 = flat index into the (B, C2, H, W) output.
    # Each program handles one contiguous tile of BLOCK output elements.
    # The tile offset (pid0 + arange) is the only scalar-tile arithmetic;
    # all per-element x-index math is a small scalar chain (one //R, then
    # multiplications/additions only) computed on that block vector.
    pid = tl.program_id(0)
    idx = pid + tl.arange(0, BLOCK)
    mask = idx < HW_R

    if DIM == 0:
        b = idx // HW
        c2 = (idx % HW) // (H * W)
        hw = idx % (H * W)
        x_idx = ((c2 // R) * C) * (H * W) + hw
    elif DIM == 1:
        b = idx // HW
        c2 = (idx % HW) // (H * W)
        hw = idx % (H * W)
        x_idx = (b * C + (c2 // R)) * (H * W) + hw
    elif DIM == 2:
        b = idx // HW
        c2 = (idx % HW) // (H * W)
        hw = idx % (H * W)
        h = hw // W
        w = hw % W
        x_idx = ((b * C + c2) * H + (h // R)) * W + w
    else:
        b = idx // HW
        c2 = (idx % HW) // (H * W)
        hw = idx % (H * W)
        h = hw // W
        w = hw % W
        x_idx = ((b * C + c2) * H + h) * W + (w // R)

    xv = tl.load(x_ptr + x_idx, mask=mask)
    yv = tl.load(y_ptr + idx, mask=mask)
    tl.store(out_ptr + idx, tl.maximum(xv, yv), mask=mask)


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

        HW = H * W
        HW_R = B * C2 * HW

        BLOCK = 1024
        while HW_R % BLOCK != 0 and BLOCK > 1:
            BLOCK //= 2

        grid = (HW_R // BLOCK,)
        _repeat_interleave_maximum_kernel[grid](
            x, y, out, C, C2, H, W, R, HW, HW_R, DIM, BLOCK=BLOCK)
        return out
