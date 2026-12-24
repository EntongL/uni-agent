import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    Oh, Ow,
    left, right, top, bottom,
    divisor,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * Oh * Ow
    mask = n < total

    # unpack linear index over (B, C, oh, ow)
    ow = n % Ow
    t = n // Ow
    oh = t % Oh
    t = t // Oh
    c = t % C
    b = t // C

    # map to source coordinate
    sw = ow - left
    sh = oh - top
    inb = (sw >= 0) & (sw < W) & (sh >= 0) & (sh < H)

    # safe source linear index (avoid out-of-bounds load)
    sw_safe = tl.where(sw >= 0, sw, 0)
    sh_safe = tl.where(sh >= 0, sh, 0)
    src = ((b * C + c) * H + sh_safe) * W + sw_safe

    v = tl.load(x_ptr + src, mask=mask & inb, other=0.0)
    # round-half-to-even of (v / divisor), matching torch.round
    t = v / divisor
    fl = tl.floor(t)
    fr = t - fl
    even = (fl.to(tl.int32) & 1) == 0
    r = tl.where(fr > 0.5, fl + 1.0, tl.where(fr < 0.5, fl, tl.where(even, fl, fl + 1.0)))
    r = tl.where(inb, r * divisor, 0.0)
    tl.store(out_ptr + n, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = pad_width
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        B, C, H, W = x.shape
        left, right, top, bottom = self.pad_width
        Oh = H + top + bottom
        Ow = W + left + right
        out = torch.empty((B, C, Oh, Ow), device=x.device, dtype=x.dtype)
        total = B * C * Oh * Ow
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_round_kernel[grid](
            x, out,
            B, C, H, W,
            Oh, Ow,
            left, right, top, bottom,
            self.rounding_divisor,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
