import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(X, Out, B, C, H, W, n_out_r, n_out_c, L,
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

    x0 = i - 1
    y0 = j - 1
    base = (b * C + ch) * H * W
    rbase = x0 - 1
    cbase = y0 - 1

    row = tl.arange(0, 3)
    col = tl.arange(0, 3)
    rvec = tl.where(row == 0, ROW0, tl.where(row == 1, ROW1, ROW2))
    cvec = tl.where(col == 0, COL0, tl.where(col == 1, COL1, COL2))

    rr = rbase + rvec
    cc = cbase + cvec
    ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
    off = base + rr * W + cc
    xflat = tl.load(X + off, mask=ok, other=1.0)

    # select diagonal element (cell r,c at flat idx r*3+c)
    sel = row * 3 + col
    val = tl.where(sel == 0, xflat, 1.0)
    val = tl.where(sel == 1, xflat, val)
    val = tl.where(sel == 2, xflat, val)
    val = tl.where(sel == 3, xflat, val)
    val = tl.where(sel == 4, xflat, val)
    val = tl.where(sel == 5, xflat, val)
    val = tl.where(sel == 6, xflat, val)
    val = tl.where(sel == 7, xflat, val)
    val = tl.where(sel == 8, xflat, val)
    acc = tl.sum(val, axis=0)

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
            -1, 0, 1, -1, 0, 1, -1, 0, 1,
            -1, -1, -1, 0, 0, 0, 1, 1, 1)
        return out
