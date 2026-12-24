import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(
    Xp, Op,
    C, H, W,
    KH, KW, DH, DW,
    PH, PW,
    SH, SW,
    L, OH, OW,
    N,
):
    pid0 = tl.program_id(0)
    nprog = tl.num_programs(0)
    for n in range(pid0, N, nprog):
        b = n // L
        w = n % L

        win_h = w // OW
        win_w = w % OW

        i0 = win_h * SH - PH
        j0 = win_w * SW - PW

        acc0 = tl.full((), 1.0, tl.float32)
        acc1 = tl.full((), 1.0, tl.float32)
        acc2 = tl.full((), 1.0, tl.float32)

        for i in range(KH):
            for j in range(KW):
                ii = i0 + i * DH
                jj = j0 + j * DW
                inb = (ii >= 0) & (ii < H) & (jj >= 0) & (jj < W)
                xb = Xp + b * C * H * W
                for c in tl.static_range(C):
                    ptr = xb + c * H * W + ii * W + jj
                    val = tl.load(ptr, mask=inb, other=1.0)
                    if c == 0:
                        acc0 = acc0 * val
                    elif c == 1:
                        acc1 = acc1 * val
                    else:
                        acc2 = acc2 * val

        res = acc0 * acc1 * acc2
        tl.store(Op + n, res)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: tuple, dilation: tuple, padding: tuple, stride: tuple):
        super().__init__()
        (KH, KW) = kernel_size
        (DH, DW) = dilation
        (PH, PW) = padding
        (SH, SW) = stride
        self.KH = KH
        self.KW = KW
        self.DH = DH
        self.DW = DW
        self.PH = PH
        self.PW = PW
        self.SH = SH
        self.SW = SW

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        KH, KW = self.KH, self.KW
        DH, DW = self.DH, self.DW
        PH, PW = self.PH, self.PW
        SH, SW = self.SH, self.SW
        OH = (H + 2 * PH - DH * (KH - 1) - 1) // SH + 1
        OW = (W + 2 * PW - DW * (KW - 1) - 1) // SW + 1
        L = OH * OW
        N = B * L

        out = torch.empty((B, L), device=x.device, dtype=x.dtype)

        _unfold_prod_kernel[(256,)](
            x, out,
            C, H, W,
            KH, KW, DH, DW,
            PH, PW,
            SH, SW,
            L, OH, OW,
            N,
        )
        return out
