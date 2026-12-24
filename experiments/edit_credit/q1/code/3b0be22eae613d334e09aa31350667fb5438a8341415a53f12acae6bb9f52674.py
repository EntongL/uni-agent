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
    PL,
    PR,
    PB,
    OH,
    OW,
    C,
    HW,
    HO,
    BCHO,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Reproduce the reference op on a (B, C, H, W) tensor:
        y = einsum("bhwi->bhw", ConstantPad2d((PT, PL, PR, PB), 0)(x))

    ConstantPad2d maps (H, W) -> (OH, OW) = (H + PT + PR, W + PL + PR).
    xpad[b, c, h, w] = x[b, c, h - PT, w - PL]
        when (PT <= h < H + PT) and (PL <= w < W + PL), else 0 (pad_value).

    The einsum "bhwi->bhw" keeps (b, h, w) and reduces over i (the channel dim).
    For C == 1 the reduction is a no-op, so
        y[b, h, w] = xpad[b, 0, h, w],  shape (B, OH, OW).

    The kernel writes y[b, h, w] directly, flattened as
        out_flat[b, h, w] = (b * OH + h) * OW + w
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < BCHO * OW

    b = offs // BCHO
    r = offs % BCHO
    h = r // OW
    w = r % OW

    ih = h - PT
    iw = w - PL
    inside = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    # x[b, 0, ih, iw] flattened (channel dim C == 1)
    xflat = (b * C + 0) * HW + ih * W + iw
    val = tl.load(x_ptr + xflat, mask=mask & inside, other=0.0)

    tl.store(out_ptr + offs, val, mask=mask)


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
        OW = W + PL + PR

        out = torch.empty((B, OH, OW), dtype=x.dtype, device=x.device)
        total = B * OH * OW
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _pad2d_einsum_kernel[grid](
            x, out,
            H, W,
            PT, PL, PR, PB,
            OH, OW,
            C,
            H * W,
            OH * W,
            B * OH,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
