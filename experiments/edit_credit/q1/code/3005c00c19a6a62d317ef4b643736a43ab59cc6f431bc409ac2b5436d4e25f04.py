import torch
import triton
import triton.language as tl
import torch.nn as nn


# Fused Hardshrink + AvgPool1d (no padding), one Triton kernel.
#
#   y = Hardshrink(x)                # y = |v|>lambd ? v : 0
#   out[p, l] = (1/KS) * sum_{k=0}^{KS-1} y[p, l*S + k]
#
# Each program loads its output row's FULL window once into a register row
# (cols [lo, lo+L)), hardshrinks it, then for every tap k does ONE in-bounds
# column-indexed register gather that picks exactly y[c, l*S + k] for each
# output l, accumulates over k, and divides by KS.  The gather index (l*S + k)
# stays in [0, L) for every in-window l, so NO masked-out element is ever read
# -> NO NaN.  Only column-indexed (axis=1) gathers with an in-range col index
# are used -- no transpose/reshape, no out-of-bounds index, no NaN.
#
#   lo   = pl*BL*S
#   row  = x[ c , lo + j ],  j in [0, L)               # (BC, L) full window row
#   gcol = (pl*S + arange(BL))*S + k                   # = l*S + k, in [0, L)
#   out  = sum_k gather(row, gcol[None, :], axis=1) / KS
#
# `l_off` (input cols for load/store) and `l_out` (output cols) are kept fully
# decoupled, so this is exact for ANY stride/kernel/padding (not just S==1).
@triton.jit
def _hs_avgpool1d_kernel(
    X, OUT,
    C, L, N,
    lambd, KS, S,
    BC: tl.constexpr, BL: tl.constexpr,
):
    pc = tl.program_id(0)
    pb = tl.program_id(1)
    pl = tl.program_id(2)

    c = pc * BC + tl.arange(0, BC)
    l_off = pl * S + tl.arange(0, BL)          # input cols = out cols (S==1)
    l_out = pl * BL + tl.arange(0, BL)         # output cols (general stride)
    cm = c < C
    lm = l_out < N
    valid = cm[:, None] & lm[None, :]

    # Full window row for this output row tile; OOB cols masked -> 0 -> hs 0.
    lo = pl * BL * S
    col = lo + tl.arange(0, L)
    lmcol = col < L
    m = cm[:, None] & lmcol[None, :]
    row = tl.load(X + pb * C * L + c[:, None] * L + col[None, :],
                  mask=m, other=0.0)
    row = tl.where(tl.abs(row) > lambd, row, 0.0)

    acc = tl.zeros((BC, BL), dtype=X.dtype.element_ty)
    for k in range(KS):
        gcol = l_off * S + k                    # in [0, L): gather col
        v = tl.gather(row, gcol[None, :], axis=1)   # (BC, BL) = y[c, l*S + k]
        acc += v
    out = acc / KS
    tl.store(OUT + pb * C * N + c[:, None] * N + l_off[None, :], out, mask=valid)


def _run(x, lambd, kernel_size, stride):
    x = x.contiguous()
    B, C, L = x.shape
    N = (L - kernel_size) // stride + 1
    out = torch.empty((B, C, N), dtype=x.dtype, device=x.device)

    BC = 32
    BL = 32
    grid = (triton.cdiv(C, BC), B, triton.cdiv(N, BL))
    _hs_avgpool1d_kernel[grid](
        x, out, C, L, N, lambd, kernel_size, stride,
        BC=BC, BL=BL,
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
