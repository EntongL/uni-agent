import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_pad1d_kernel(
    x_ptr, out_ptr,
    C, L, Lp,
    pad_left, pad_right, pad_value,
    BLOCK: tl.constexpr,
):
    # row index covers batch*channels
    row = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    # source column in [0, L)
    cols = c - pad_left
    xmask = (cols >= 0) & (cols < L)
    x = tl.load(x_ptr + row * L + cols, mask=xmask, other=0.0)
    val = tl.math.rsqrt(x)
    outmask = (c >= 0) & (c < Lp)
    out = tl.where(xmask, val, pad_value)
    tl.store(out_ptr + row * Lp + c, out, mask=outmask)


class ModelNew(nn.Module):
    def __init__(self, padding, value):
        super().__init__()
        self.padding = tuple(padding)
        self.value = value

    def forward(self, x):
        batch, C, L = x.shape
        pad_left, pad_right = self.padding
        Lp = L + pad_left + pad_right
        out = torch.empty((batch, C, Lp), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(Lp)
        grid = (batch * C,)
        _rsqrt_pad1d_kernel[grid](
            x, out, C, L, Lp,
            pad_left, pad_right, self.value,
            BLOCK=BLOCK,
        )
        return out
