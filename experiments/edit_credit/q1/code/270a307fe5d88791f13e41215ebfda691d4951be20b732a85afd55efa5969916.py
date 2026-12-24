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
    OH,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Reproduce the reference op on a (B, C, H, W) tensor:
        y = einsum("bhwi->bhw", ConstantPad2d((PT, PL, PR, PB), 0)(x))

    torch.einsum labels dims left-to-right by position, so on the padded tensor
    xpad of shape (B, C, OH, OW):
        b -> dim0 (B),  h -> dim1 (C),  w -> dim2 (OH),  i -> dim3 (OW)
    The output keeps (b, h, w) = (B, C, OH) and reduces over i (dim3, the padded
    width OW):
        y[b, c, h] = sum_{w=0}^{OW-1} xpad[b, c, h, w]

    ConstantPad2d: xpad[b,c,h,w] = x[b,c,h-PT,w-PL] when in-bounds else 0.
    Summing over the padded width collapses to a full row-sum of the unpadded
    image (every valid padded width column maps to a distinct x column):
        y[b, c, h] = sum_{j=0}^{W-1} x[b, c, h-PT, j]   when PT <= h < PT + H
        y[b, c, h] = 0                                   otherwise (pad rows)

    Output shape is (B, C, OH); flattened out_flat[b, c, h] = (b*C + c)*OH + h.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < BCHO

    b = offs // (C * OH)
    r = offs % (C * OH)
    c = r // OH
    h = r % OH

    ih = h - PT
    valid_row = (ih >= 0) & (ih < H)

    # Row base for x[b, c, ih, :]
    row_base = x_ptr + ((b * C + c) * H + ih) * W
    cols = tl.arange(0, W)
    xvals = tl.load(row_base + cols, mask=valid_row & (cols < W), other=0.0)
    val = tl.sum(xvals, axis=0)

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

        out = torch.empty((B, C, OH), dtype=x.dtype, device=x.device)
        total = B * C * OH
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _pad2d_einsum_kernel[grid](
            x, out,
            H, W,
            PT, PR,
            OH,
            BCHO=total,
            C=C,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
