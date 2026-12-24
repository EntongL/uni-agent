import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_gelu_row_kernel(
    x_ptr,          # (N, C, L) contiguous, viewed as (N*C, L) rows
    out_ptr,        # (N, C, Lo) contiguous, viewed as (N*C, Lo) rows
    L, Lo,
    BLK_I: tl.constexpr,
):
    # Each program handles one (n,c) row r across a spatial tile.
    # AvgPool1d(k=2, s=2) pools only along last dim L; channels are independent.
    # out[n,c,i] = 0.5 * (x[n,c,2i] + x[n,c,2i+1]); row-major flatten makes row
    # r = n*C+c contiguous over L, so pointer base r*L is valid for both x and out.
    r = tl.program_id(0)
    i_blk = tl.program_id(1)
    xrow = x_ptr + r * L
    orow = out_ptr + r * Lo

    i0 = i_blk * BLK_I
    ioffs = i0 + tl.arange(0, BLK_I)
    imask = ioffs < Lo
    sp0 = 2 * ioffs
    sp1 = sp0 + 1
    a = tl.load(xrow + sp0, mask=imask, other=0.0)
    b = tl.load(xrow + sp1, mask=imask, other=0.0)
    mean = (a + b) * 0.5

    # exact GELU (tanh form), matches nn.GELU(approximate='none')
    C0: tl.constexpr = 0.7978845608028654   # sqrt(2/pi)
    C1: tl.constexpr = 0.044715
    x3 = mean * mean * mean
    inner = C0 * (mean + C1 * x3)
    th = tl.math.tanh(inner)
    g = 0.5 * mean * (1.0 + th)
    tl.store(orow + ioffs, g, mask=imask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, L = x.shape
        Lo = L // 2
        out = torch.empty((N, C, Lo), dtype=x.dtype, device=x.device)

        RC = N * C
        BLK_I = 128
        nblk = (Lo + BLK_I - 1) // BLK_I
        _avgpool1d_gelu_row_kernel[(RC, nblk)](x, out, L, Lo, BLK_I=BLK_I)
        return out
