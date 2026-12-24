import torch
import torch.nn as nn
import triton
import triton.language as tl


# Hardshrink + AvgPool1d (no padding), fused.
# Window columns for out-tile [pl*S, pl*S+BL):  col = pl*S + k + r, k in [0,KS).
# One masked load (mask inwin & lm & cm, other=-inf -> hardshrink(-inf) = -inf).
# Per k: gather each output's k-window (inwin rows, else -inf); tl.maximum over
# k picks the in-window element (interior windows: exactly one inwin).  / KS.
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
    l_off = pl * S + tl.arange(0, BL)
    col = pl * S + tl.arange(0, KS * BL)
    k = col // BL
    r = col % BL
    inwin = k < KS
    cm = c < C
    lm = col < L
    m = cm[:, None] & lm[None, :] & inwin[None, :]
    x = tl.load(X + pb * C * L + c[:, None] * L + col[None, :],
                mask=m, other=float('-inf'))
    x = tl.where(tl.abs(x) > lambd, x, 0.0)

    win = tl.full((BC, KS * BL), float('-inf'), dtype=X.dtype.element_ty)
    for kk in range(KS):
        w = tl.where(k[None, :] == kk, x, float('-inf'))
        win = tl.maximum(win, w)

    l_mask = l_off < N
    valid = cm[:, None] & l_mask[None, :]
    out = tl.full((BC, BL), float('-inf'), dtype=X.dtype.element_ty)
    for kk in range(KS):
        ridx = (l_off - kk) * BL + tl.arange(0, BL)
        cand = tl.gather(win, ridx[None, :], axis=1)
        out = tl.maximum(out, cand)
    out = out / KS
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
