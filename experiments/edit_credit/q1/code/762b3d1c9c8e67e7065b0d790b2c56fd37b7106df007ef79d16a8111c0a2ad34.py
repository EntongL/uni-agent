import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(
    x_ptr, y_ptr,
    C, H, W, H_out, W_out,
    left, top,
    divisor,
    BLOCK: tl.constexpr,
):
    # One program handles one output row (b, c, h) as a single contiguous 2D
    # tile of length W_out.  The row id is decomposed with plain integer
    # arithmetic; the gather/scatter is done with block pointers so the NPU
    # does the addressing rather than per-element integer math.
    pid = tl.program_id(0)
    h = pid // W_out
    c = (pid // W_out) // H_out
    b = (pid // W_out) // H_out // C

    sh = h - top
    sw0 = -left
    row_valid = (sh >= 0) & (sh < H)

    x_base = x_ptr + ((b * C + c) * H + sh) * W
    y_base = y_ptr + pid * W_out

    # Source tile: one row of the (unpadded) input, shifted left by `left`.
    # boundary_check=(0,) clamps reads that fall outside [0, W) to zero, so
    # out-of-range (padding) lanes read 0.0 without needing `other`.
    src_x = tl.make_block_ptr(
        base=x_base,
        shape=(W,),
        strides=(1,),
        offsets=(sw0,),
        block_shape=(BLOCK,),
        order=(0,),
    )
    # Destination tile: the full output row.
    dst_y = tl.make_block_ptr(
        base=y_base,
        shape=(W_out,),
        strides=(1,),
        offsets=(0,),
        block_shape=(BLOCK,),
        order=(0,),
    )

    x = tl.load(src_x, boundary_check=(0,))
    if row_valid:
        x = tl.where((x > 0.0) | (x < 0.0), x, 0.0)

    # round(x / divisor) * divisor, mirroring torch.round (round-half-to-even)
    # exactly: floor(x/d) is exact in float32 because the divisor is a power of
    # two, and frac + frac == 1.0 only for the exact half case.
    t = x / divisor
    f = tl.math.floor(t)
    frac = t - f
    half = frac + frac == 1.0
    odd = f > 0.0
    r = tl.where(half & odd, f + 1.0, f)
    y = r * divisor

    tl.store(dst_y, y)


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
            left, top,
            divisor, BLOCK=BLOCK,
        )
        return y
