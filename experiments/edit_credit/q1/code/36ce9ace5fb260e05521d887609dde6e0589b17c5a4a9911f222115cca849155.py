import torch
import torch.nn as nn
import triton
import triton.language as tl


# Hardshrink + AvgPool1d (no padding), fused in one Triton kernel.
# For out-tile rows l in [pl*S, pl*S+BL), window cols = l*S + [0,KS).
# ONE masked load over cols [pl*S, pl*S+KBL): mask inwin&lm&cm, other=-inf ->
# hardshrink(|-inf|>lambd) = -inf, so out-of-window cols carry -inf. Per k,
# gather each output's in-window element (index pl*S+k*BL+(l-k), else -inf);
# tl.maximum over k selects it; result / KS.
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
    l_off = pl * S + tl.arange(0, BL)
    cm = c < C
    lm = l_off < N
    valid = cm[:, None] & lm[None, :]

    # window columns
    col = pl * S + tl.arange(0, KBL)
    kcol = col // BL
    rcol = col % BL
    inwin = kcol < KS
    lmcol = col < L
    m = cm[:, None] & lmcol[None, :] & inwin[None, :]
    x = tl.load(X + pb * C * L + c[:, None] * L + col[None, :],
                mask=m, other=float('-inf'))
    x = tl.where(tl.abs(x) > lambd, x, 0.0)
    xk = tl.where(inwin[None, :], x, float('-inf'))

    out = tl.full((BC, BL), float('-inf'), dtype=X.dtype.element_ty)
    for k in range(KS):
        # out l's in-window element = input col l*S+k = window col k*BL+(l-k).
        r = l_off - k
        widx = tl.where((r >= 0) & (r < BL), k * BL + r, -1)
        cand = tl.gather(xk, tl.where(widx >= 0, widx, 0)[None, :], axis=1)
        cand = tl.where((widx >= 0) & (widx < KBL), cand, float('-inf'))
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
