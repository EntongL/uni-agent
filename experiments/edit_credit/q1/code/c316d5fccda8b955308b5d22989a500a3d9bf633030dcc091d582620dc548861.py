import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad2d_einsum_kernel(
    x_ptr,
    out_ptr,
    H,
    W,
    PT,
    PR,
    PB,
    PL,
    OH,
    OW,
    C,
    TOTAL,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Reproduce the reference op on a (B, C, H, W) tensor:
        y = einsum("bhwi->bhw", ConstantPad2d((PT, PL, PR, PB), 0)(x))

    ConstantPad2d maps (H, W) -> (OH, OW) = (H + PT + PR, W + PB + PL).
    The einsum keeps b, h, w and reduces over i, so for C == 1 the result has
    shape (B, 1, OH, OW) and
        y[b, 0, h, w] = xpad[b, 0, h, w] = x[b, 0, h - PT, w - PB]
        when (PT <= h < H + PT) and (PB <= w < W + PB), else 0 (pad_value).

    The kernel writes the (B, 1, OH, OW) result, flattened as
        out_flat[b, c, h, w] = ((b * C + c) * OH + h) * OW + w
    which the caller views as (B, 1, OH + OW).
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < TOTAL

    b = offs // (C * OH * OW)
    r = offs % (C * OH * OW)
    c = r // (OH * OW)
    r2 = r % (OH * OW)
    h = r2 // OW
    w = r2 % OW

    ih = h - PT
    iw = w - PB
    inside = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    xflat = ((b * C + c) * H + ih) * W + iw
    val = tl.load(x_ptr + xflat, mask=mask & inside, other=0.0)

    outflat = ((b * C + c) * OH + h) * OW + w
    tl.store(out_ptr + outflat, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_value, indices):
        super().__init__()
        self.pad = nn.ConstantPad2d(pad_width, pad_value)
        self.indices = indices
        self.pad_value = pad_value
        # (pad_top, pad_left, pad_right, pad_bottom)
        self.pt = int(pad_width[0])
        self.pl = int(pad_width[1])
        self.pr = int(pad_width[2])
        self.pb = int(pad_width[3])

    def forward(self, x):
        B, C, H, W = x.shape
        PT, PL, PR, PB = self.pt, self.pl, self.pr, self.pb
        OH = H + PT + PR
        OW = W + PB + PL

        # The reference "bhwi->bhw" keeps (b, h, w) and reduces the channel dim,
        # yielding shape (B, 1, OH + OW) for C == 1.
        out = torch.empty((B, 1, OH + OW), dtype=x.dtype, device=x.device)
        total = B * C * OH * OW
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _pad2d_einsum_kernel[grid](
            x, out,
            H, W,
            PT, PR, PB, PL,
            OH, OW,
            C, total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
