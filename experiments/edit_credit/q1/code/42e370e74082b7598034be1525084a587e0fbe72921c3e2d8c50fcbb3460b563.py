import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(
    x_ptr, y_ptr,
    C, H, W, H_out, W_out,
    left, right, top, bottom,
    divisor,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid // C
    c = pid % C
    b = r // H_out
    h = r % H_out

    src_h = h - top
    src_w0 = c - left
    src_in = (src_h >= 0) & (src_h < H) & (src_w0 >= 0) & (src_w0 < W)

    src_base = ((b * C + c) * H + src_h) * W
    offs = tl.arange(0, BLOCK)
    mask = offs < W_out

    x = tl.load(x_ptr + src_base + src_w0 + offs, mask=src_in & mask, other=0.0)
    y = tl.floor(x / divisor + 0.5) * divisor
    tl.store(y_ptr + (r * W_out) + offs, y, mask=mask)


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
        grid = (B * C * H_out,)
        _pad_round_kernel[grid](
            x, y, C, H, W, H_out, W_out,
            left, right, top, bottom,
            divisor, BLOCK=BLOCK,
        )
        return y
