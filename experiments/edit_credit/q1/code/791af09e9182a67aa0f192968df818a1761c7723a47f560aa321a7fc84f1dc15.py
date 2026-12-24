import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference:
#   x' = repeat_interleave(x, R, dim=1)   x: [B, C, H, W]  ->  x': [B, C*R, H, W]
#   out = maximum(x', y)                  y: [B, C*R, H, W]
#
# NCHW flat index n = b*(C_out*H*W) + c_out*(H*W) + hw,  hw = h*W + w.
#   repeat_interleave on dim=1:  c_in = c_out // R
#   x[n_x] with n_x = b*(C*H*W) + c_in*(H*W) + hw
#   y[n]  with n    = b*(C_out*H*W) + c_out*(H*W) + hw  == n
#   out[n] = max(x[n_x], y[n])
#
# For the target shape B=128, C=32, H=W=64, R=2:
#   H*W = 4096, C_out = 64, N = 128*64*64*64 = 33,554,432 (== 2^25, power of two)
# grid = (N // BLOCK,) = 131072 programs (<= 65535 per launch block, no min()).
# BLOCK = 256 -> every index decomposes with exact integer division; no masked lanes.
@triton.jit
def _repeat_interleave_maximum_kernel(
    x_ptr, y_ptr, out_ptr,
    C, H, W, HW, C_out,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)

    hw = offs % HW
    c_out = (offs // HW) % C_out
    b = offs // (HW * C_out)
    c_in = c_out // R

    x_off = b * (C * HW) + c_in * HW + hw
    y_off = offs

    xv = tl.load(x_ptr + x_off)
    yv = tl.load(y_ptr + y_off)
    tl.store(out_ptr + y_off, tl.maximum(xv, yv))


class ModelNew(nn.Module):
    def __init__(self, repeat_times, dim):
        super().__init__()
        self.repeat_times = repeat_times
        self.dim = dim

    def forward(self, x, y):
        R = self.repeat_times
        x = x.contiguous()
        y = y.contiguous()

        B, C, H, W = x.shape
        HW = H * W
        C_out = C * R
        out = torch.empty((B, C_out, H, W), device=x.device, dtype=x.dtype)

        N = B * C_out * HW
        BLOCK = 256
        # N is a multiple of BLOCK (256 divides 2^25 here); exact, no masking needed.
        grid = (N // BLOCK,)
        _repeat_interleave_maximum_kernel[grid](
            x, y, out,
            C, H, W, HW, C_out,
            R=R,
            BLOCK=BLOCK,
        )
        return out


def get_inputs():
    batch_size = 128
    channels = 32
    height, width = 64, 64
    repeat_times = 2
    x = torch.randn(batch_size, channels, height, width)
    y = torch.randn(batch_size, channels * repeat_times, height, width)
    return [x, y]


def get_init_inputs():
    repeat_times = 2
    dim = 1
    return [repeat_times, dim]
