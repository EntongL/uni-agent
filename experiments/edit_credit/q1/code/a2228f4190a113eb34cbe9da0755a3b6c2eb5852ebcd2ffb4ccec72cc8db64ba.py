import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    OH, OW,
    SH, SW, DH, DW, PH, PW,
    KH, KW,
    CKKW: tl.constexpr,
    OWp: tl.constexpr,
):
    b = tl.program_id(0)
    oh = tl.program_id(1)

    KKW = KH * KW
    base = b * (C * H * W)

    ow = tl.arange(0, OWp)
    owc = ow < OW
    acc = tl.full((OWp,), 1.0, dtype=x_ptr.dtype.element_ty)

    for r in tl.static_range(CKKW):
        c = r // KKW
        rem = r % KKW
        kh = rem // KW
        kw = rem % KW
        row = oh * SH - PH + kh * DH
        rowok = (row >= 0) & (row < H)
        col = ow * SW - PW + kw * DW
        colok = (col >= 0) & (col < W)
        inb = rowok & colok & owc
        addr = base + c * (H * W) + row * W + col
        v = tl.load(x_ptr + addr, mask=inb, other=0.0)
        acc = acc * v

    oidx = b * (OH * OW) + oh * OW + ow
    tl.store(out_ptr + oidx, acc, mask=owc)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.KH = int(kernel_size[0]); self.KW = int(kernel_size[1])
        self.DH = int(dilation[0]); self.DW = int(dilation[1])
        self.PH = int(padding[0]); self.PW = int(padding[1])
        self.SH = int(stride[0]); self.SW = int(stride[1])

    def forward(self, x):
        B, C, H, W = x.shape
        KH, KW = self.KH, self.KW
        DH, DW = self.DH, self.DW
        PH, PW = self.PH, self.PW
        SH, SW = self.SH, self.SW
        OH = (H + 2 * PH - DH * (KH - 1) - 1) // SH + 1
        OW = (W + 2 * PW - DW * (KW - 1) - 1) // SW + 1
        dev = x.device
        out = torch.empty((B, OH * OW), dtype=x.dtype, device=dev)

        CKKW = C * KH * KW
        OWp = triton.next_power_of_2(OW)
        if OWp < 2:
            OWp = 2

        grid = (B, OH)
        _unfold_prod_kernel[grid](
            x, out,
            B, C, H, W,
            OH, OW,
            SH, SW, DH, DW, PH, PW,
            KH, KW,
            CKKW,
            OWp,
        )
        return out
