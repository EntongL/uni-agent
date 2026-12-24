import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bankers_round(t):
    # Emulate torch.round (round-to-nearest, ties to even) on the integer
    # value t = x / divisor. Works for the float32 magnitudes seen here.
    f = tl.floor(t)
    r = t - f
    up = tl.where(r > 0.5, 1.0, 0.0)
    tie = tl.where(r == 0.5, 1.0, 0.0)
    frac_is_odd = (f - tl.floor(f / 2.0) * 2.0) > 0.0
    up = up + tie * tl.where(frac_is_odd, 1.0, 0.0)
    return f + up


@triton.jit
def _pad_round_kernel(
    x_ptr, y_ptr,
    B, C, H, W, H_out, W_out,
    left, right, top, bottom,
    divisor,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    h = pid // W_out
    w = pid % W_out
    c = h // H_out
    b = c // C

    # source coordinate for each output axis, guarded by explicit bounds
    sh = h - top
    sw = w - left
    in_bounds = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)

    x = tl.load(x_ptr + (((b * C + c) * H + sh) * W + sw), mask=in_bounds, other=0.0)
    y = _bankers_round(x / divisor) * divisor
    tl.store(y_ptr + (((b * C + c) * H_out + h) * W_out + w), y)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = tuple(pad_width)
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        B, C, H, W = x.shape
        left, right, top, bottom = self.pad_width
        divisor = self.rounding_divisor
        H_out = H + top + bottom
        W_out = W + left + right
        y = torch.empty((B, C, H_out, W_out), device=x.device, dtype=x.dtype)

        BLOCK = triton.next_power_of_2(W_out)
        grid = (B * C * H_out * W_out,)
        _pad_round_kernel[grid](
            x, y, B, C, H, W, H_out, W_out,
            left, right, top, bottom,
            divisor, BLOCK=BLOCK,
        )
        return y
