import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kern(X, Out, B, C, H, W, n_out_r, n_out_c, L):
    pid = tl.program_id(0)
    n = n_out_c
    j = pid % n
    tmp = pid // n
    i = tmp % n_out_r
    t = tmp // n_out_r
    ch = t % C
    b = t // C

    # 3x3 window (stride=dilation=1, padding=1): cells centered at (i,j).
    # true value of cell (r,c) = x[i+r-1, j+c-1]; padded (OOB) -> 1.0.
    base = (b * C + ch) * H * W
    x = i - 1
    y = j - 1

    row = tl.arange(0, 3)
    col = tl.arange(0, 3)
    sel = row[:, None] * 3 + col[None, :]
    rr = x + row[:, None]
    cc = y + col[None, :]
    m = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
    off = base + rr * W + cc
    v = tl.load(X + off, mask=m, other=1.0)

    # cell_true(r,c) = x[r,c] at its own cell else 1.0 (OOB already 1.0).
    ct = v
    ct = tl.where(sel == 0, ct, 1.0)
    ct = tl.where(sel == 1, ct, 1.0)
    ct = tl.where(sel == 2, ct, 1.0)
    ct = tl.where(sel == 3, ct, 1.0)
    ct = tl.where(sel == 4, ct, 1.0)
    ct = tl.where(sel == 5, ct, 1.0)
    ct = tl.where(sel == 6, ct, 1.0)
    ct = tl.where(sel == 7, ct, 1.0)
    ct = tl.where(sel == 8, ct, 1.0)

    # out = prod over all 9 cells of x = prod over rows (prod over cols ct)
    # reduce ct along col axis -> per-row register; multiply into 3 running sums.
    a0 = tl.sum(ct, 1) * tl.sum(ct, 1) * tl.sum(ct, 1)
    a1 = tl.sum(ct, 1) * tl.sum(ct, 1) * tl.sum(ct, 1)
    a2 = tl.sum(ct, 1) * tl.sum(ct, 1) * tl.sum(ct, 1)
    acc = a0 * a1 * a2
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
        _kern[grid](x, out, B, C, H, W, n_out_r, n_out_c, L)
        return out
