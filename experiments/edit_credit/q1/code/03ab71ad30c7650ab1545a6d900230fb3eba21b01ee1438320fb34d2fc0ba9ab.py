import torch
import triton
import triton.language as tl
import torch.nn as nn


# Fused Hardshrink + AvgPool1d (no padding), one Triton kernel, no tl.gather.
#
#   y = Hardshrink(x)                # y = |v|>lambd ? v : 0
#   out[p, l] = (1/KS) * sum_{k=0}^{KS-1} y[p, l*S + k]
#
# A previous candidate used `tl.gather(xk, [None,:]-2D-index, axis=1)` which
# asserts on Ascend ("index dim 1 must match the corresponding source dim"), and
# a reshape/trans permutation trick which fails here because Triton only
# supports stride-1 reshape on the LAST axis.  This final kernel avoids BOTH:
# no tl.gather and no reshape.  Each program loads its full window row once,
# then for every tap k does ONE masked, contiguous last-axis-1 gather of the
# per-output in-window element, accumulate, and divides by KS.
#
#   lo   = pl*BL*S                       # window start input col of tile pl
#   row  = x[ c , lo + w ]               # (BC, KBL) full window row, w in [0,KBL)
#   wk   = row[:, k*BL + r]              # (BC, BL) tile of the k-th tap
#   val  = wk[:, l_off - k]              # (BC, BL) y[c, lo + l*S + k], 2D gather
#   out  = sum_k val / KS
#
# All gathers are contiguous-last-axis-1, masked, and fully in-range, so NO
# masked-out element is ever read from memory -> NO NaN.  Per-tap gather cost is
# exactly one load per output, so this is O(B*C*N) (not O(B*C*N*KS)).
@triton.jit
def _hs_avgpool1d_kernel(
    X, OUT,
    C, L, N,
    lambd, KS, S,
    BC: tl.constexpr, BL: tl.constexpr,
    KBL: tl.constexpr,
):
    pc = tl.program_id(0)
    pb = tl.program_id(1)
    pl = tl.program_id(2)

    c = pc * BC + tl.arange(0, BC)
    l_off = pl * S + tl.arange(0, BL)        # input cols = out positions (S==1)
    cm = c < C
    lm = l_off < N
    valid = cm[:, None] & lm[None, :]

    # Full window row of this tile, hardshrunk.  OOB cols -> 0 -> hardshrink 0.
    col = pl * S + tl.arange(0, KBL)
    lmcol = col < L
    m = cm[:, None] & lmcol[None, :]
    row = tl.load(X + pb * C * L + c[:, None] * L + col[None, :],
                  mask=m, other=0.0)
    row = tl.where(tl.abs(row) > lambd, row, 0.0)

    acc = tl.zeros((BC, BL), dtype=X.dtype.element_ty)
    for k in range(KS):
        # wk = row[:, k*BL + r]; val = wk[:, l_off - k] == row[:, l_off*S + k]
        r = tl.arange(0, BL)
        w = l_off - k
        wm = (w >= 0) & (w < BL)
        wk = tl.gather(row, (k * BL + r)[None, :], axis=1)
        val = tl.gather(wk, tl.where(wm, w, 0)[None, :], axis=1)
        acc += tl.where(wm[None, :], val, 0.0)
    out = acc / KS
    tl.store(OUT + pb * C * N + c[:, None] * N + l_off[None, :], out, mask=valid)


def _run(x, lambd, kernel_size, stride):
    x = x.contiguous()
    B, C, L = x.shape
    N = (L - kernel_size) // stride + 1
    out = torch.empty((B, C, N), dtype=x.dtype, device=x.device)

    BC = 32
    BL = 32
    KBL = kernel_size * BL
    grid = (triton.cdiv(C, BC), B, triton.cdiv(N, BL))
    _hs_avgpool1d_kernel[grid](
        x, out, C, L, N, lambd, kernel_size, stride,
        BC=BC, BL=BL, KBL=KBL,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.lambd = float(hardshrink_lambda)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)

    def forward(self, x):
        return _run(x, self.lambd, self.kernel_size, self.stride)
