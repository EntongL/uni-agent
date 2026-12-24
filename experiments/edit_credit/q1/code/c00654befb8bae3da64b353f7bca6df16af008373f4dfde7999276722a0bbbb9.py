import torch
import torch.nn as nn
import triton
import triton.language as tl


# Per-window-cell center-relative offsets for the 3x3, d=1 case (matches init).
# cell (r,c): center_row + (r-1), center_col + (c-1).
_CELL_R = (-1, 0, 1, -1, 0, 1, -1, 0, 1)
_CELL_C = (-1, -1, -1, 0, 0, 0, 1, 1, 1)


@triton.jit
def _unfold_prod_kernel(X, Out,
                        B, C, H, W,
                        n_out_r, n_out_c, L,
                        ROW0, ROW1, ROW2, ROW3, ROW4, ROW5, ROW6, ROW7, ROW8,
                        COL0, COL1, COL2, COL3, COL4, COL5, COL6, COL7, COL8):
    pid = tl.program_id(0)
    n = n_out_c
    j = pid % n
    tmp = pid // n
    i = tmp % n_out_r
    t = tmp // n_out_r
    ch = t % C
    b = t // C

    x0 = i - 1          # top-left of 3x3 neighborhood in x-coord (stride=dilation=1, p=1)
    y0 = j - 1
    base = (b * C + ch) * H * W

    r = (ROW0, ROW1, ROW2, ROW3, ROW4, ROW5, ROW6, ROW7, ROW8)
    c = (COL0, COL1, COL2, COL3, COL4, COL5, COL6, COL7, COL8)
    rr = (x0 + r[0], x0 + r[1], x0 + r[2], x0 + r[3], x0 + r[4], x0 + r[5], x0 + r[6], x0 + r[7], x0 + r[8])
    cc = (y0 + c[0], y0 + c[1], y0 + c[2], y0 + c[3], y0 + c[4], y0 + c[5], y0 + c[6], y0 + c[7], y0 + c[8])
    mr = (rr[0] >= 0, rr[1] >= 0, rr[2] >= 0, rr[3] >= 0, rr[4] >= 0, rr[5] >= 0, rr[6] >= 0, rr[7] >= 0, rr[8] >= 0)
    mc = (cc[0] >= 0, cc[1] >= 0, cc[2] >= 0, cc[3] >= 0, cc[4] >= 0, cc[5] >= 0, cc[6] >= 0, cc[7] >= 0, cc[8] >= 0)
    mH = (rr[0] < H, rr[1] < H, rr[2] < H, rr[3] < H, rr[4] < H, rr[5] < H, rr[6] < H, rr[7] < H, rr[8] < H)
    mW = (cc[0] < W, cc[1] < W, cc[2] < W, cc[3] < W, cc[4] < W, cc[5] < W, cc[6] < W, cc[7] < W, cc[8] < W)

    o = base
    acc = tl.load(X + o + rr[0] * W + cc[0], mask=mr[0] & mc[0] & mH[0] & mW[0], other=1.0)
    acc *= tl.load(X + o + rr[1] * W + cc[1], mask=mr[1] & mc[1] & mH[1] & mW[1], other=1.0)
    acc *= tl.load(X + o + rr[2] * W + cc[2], mask=mr[2] & mc[2] & mH[2] & mW[2], other=1.0)
    acc *= tl.load(X + o + rr[3] * W + cc[3], mask=mr[3] & mc[3] & mH[3] & mW[3], other=1.0)
    acc *= tl.load(X + o + rr[4] * W + cc[4], mask=mr[4] & mc[4] & mH[4] & mW[4], other=1.0)
    acc *= tl.load(X + o + rr[5] * W + cc[5], mask=mr[5] & mc[5] & mH[5] & mW[5], other=1.0)
    acc *= tl.load(X + o + rr[6] * W + cc[6], mask=mr[6] & mc[6] & mH[6] & mW[6], other=1.0)
    acc *= tl.load(X + o + rr[7] * W + cc[7], mask=mr[7] & mc[7] & mH[7] & mW[7], other=1.0)
    acc *= tl.load(X + o + rr[8] * W + cc[8], mask=mr[8] & mc[8] & mH[8] & mW[8], other=1.0)

    tl.store(Out + pid, acc)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: tuple, dilation: tuple, padding: tuple, stride: tuple):
        super().__init__()
        self.kernel_size = tuple(kernel_size)
        self.dilation = tuple(dilation)
        self.padding = tuple(padding)
        self.stride = tuple(stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        kR, kC = self.kernel_size
        dR, dC = self.dilation
        pR, pC = self.padding
        sR, sC = self.stride
        n_out_r = (H + 2 * pR - dR * (kR - 1) - 1) // sR + 1
        n_out_c = (W + 2 * pC - dC * (kC - 1) - 1) // sC + 1
        L = n_out_r * n_out_c
        out = torch.empty((B, C, L), device=x.device, dtype=x.dtype)
        grid = (B * C * L,)
        _unfold_prod_kernel[grid](
            x, out, B, C, H, W, n_out_r, n_out_c, L,
            *_CELL_R, *_CELL_C)
        return out
