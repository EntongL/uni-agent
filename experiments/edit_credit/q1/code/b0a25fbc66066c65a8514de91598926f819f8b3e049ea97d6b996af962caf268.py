import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_maximum_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    C,          # channels (dim of x)
    H,
    W,
    R,          # repeat_times
    HW,         # H * W
    TILE: tl.constexpr,
):
    # Grid: (B, HW). Each program handles one (b, hw) spatial location across
    # all channels. repeat_interleave along dim=1 duplicates each input channel
    # R times consecutively, so output channel c_out maps to input channel c_in = c_out // R.
    b = tl.program_id(0)
    hw = tl.program_id(1)

    c_out = tl.arange(0, TILE)
    c_in = c_out // R
    mask = c_out < C * R

    x_off = b * C * HW + c_in * HW + hw
    y_off = b * C * R * HW + c_out * HW + hw

    x_val = tl.load(x_ptr + x_off, mask=mask)
    y_val = tl.load(y_ptr + y_off, mask=mask)

    res = tl.maximum(x_val, y_val)
    tl.store(out_ptr + y_off, res, mask=mask)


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
        out = torch.empty((B, C * R, H, W), device=x.device, dtype=x.dtype)

        # TILE must be a power of two >= C * R
        TILE = triton.next_power_of_2(C * R)
        grid = (B, HW)
        _repeat_interleave_maximum_kernel[grid](
            x, y, out, C, H, W, R, HW, TILE=TILE,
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
