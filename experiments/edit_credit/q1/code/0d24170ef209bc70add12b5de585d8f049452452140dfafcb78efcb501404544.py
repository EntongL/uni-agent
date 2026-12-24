import torch
import torch.nn as nn
import triton
import triton.language as tl


# Hardshrink + AvgPool1d (no padding), fused in one kernel.
# Load neighborhood rows for the C-slab; OOB cols masked -> other=-inf, then
# hardshrink(|-inf|>lambd) -> -inf.  Per output l, window [l*S, l*S+KS) maps to
#   col = l*S + t + (l - t)  (t=k in [0,KS)); exactly one k is in-window.
# For each k, gather the diagonal (per-row r index = (l-k)*BL + r) and
# tl.maximum picks the in-window value (others -inf); result / KS.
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
    local = tl.arange(0, KBL)
    m = (c[:, None] < C) & ((c[:, None] * S + local[None, :]) < L)
    x = tl.load(X + pb * C * L + c[:, None] * L + (c[:, None] * S + local[None, :]),
                mask=m, other=float('-inf'))
    x = tl.where(tl.abs(x) > lambd, x, 0.0)

    xr = tl.reshape(x, (BC, KS, BL))
    l_off = pl * S + tl.arange(0, BL)
    l_mask = l_off < N
    valid = (c[:, None] < C) & l_mask[None, :]

    out = tl.full((BC, BL), float('-inf'), dtype=X.dtype.element_ty)
    for k in range(KS):
        ridx = (l_off - k) * BL + tl.arange(0, BL)
        cand = tl.gather(xr, ridx[None, :], axis=1)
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
        BC=BC, BL=BL, KBL=kernel_size * BL,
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
