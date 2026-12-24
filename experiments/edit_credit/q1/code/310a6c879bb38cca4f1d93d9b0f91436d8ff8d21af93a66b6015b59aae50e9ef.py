import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_maximum_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    HW,
    R,
    TILE: tl.constexpr,
):
    # Grid: (B, 256). Each program handles a c_out vector tile (size TILE, a power
    # of two >= C*R) and strides over all hw spatial positions. repeat_interleave
    # along dim=1 duplicates each input channel R times, so c_out maps to c_in = c_out // R.
    b = tl.program_id(0)
    pid = tl.program_id(1)
    npg = tl.num_programs(1)

    c_out = tl.arange(0, TILE)
    c_in = c_out // R

    x_off = b * HW + c_in * HW
    y_off = b * HW + c_out * HW

    for hw in tl.range(0, HW, npg):
        h = hw + pid
        mask = h < HW
        xo = x_off + h
        yo = y_off + h
        x_val = tl.load(x_ptr + xo, mask=mask)
        y_val = tl.load(y_ptr + yo, mask=mask)
        res = tl.maximum(x_val, y_val)
        tl.store(out_ptr + yo, res, mask=mask)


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

        TILE = triton.next_power_of_2(C * R)
        grid = (B, 256)
        _repeat_interleave_maximum_kernel[grid](
            x, y, out, HW, R, TILE=TILE,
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
