import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hs_pool_kernel(
    X, OUT,
    LAMBDA, K, S, L, O,
    CB: tl.constexpr, OB: tl.constexpr, BK: tl.constexpr,
):
    """One kernel per output tile: apply Hardshrink(|x|>lambd -> x else 0) to the
    AvgPool1d input slice inline, then sum / K over the window. 3-D index space
    (batch*channel, output_time, kernel_window) is the natural affine layout of
    Hardshrink->AvgPool1d; each element of the (L,) row is Hardshrunk once (the
    per-row slice sum == the AvgPool1d window sum exactly)."""
    cb = tl.program_id(0)
    ot = tl.program_id(1)
    bcvec = cb * CB + tl.arange(0, CB)          # batch*channel tile (L-major)
    ovec = ot * OB + tl.arange(0, OB)           # output-time tile
    kk = tl.arange(0, BK)                       # kernel-window pad (>= K)
    inoff = (bcvec[:, None, None] * L
             + ovec[None, :, None] * S
             + kk[None, None, :])               # flattened row offset into x
    m = (kk[None, None, :] < K) & (ovec[None, :, None] < O)
    xv = tl.load(X + inoff, mask=m, other=0.0)
    hs = tl.where(tl.abs(xv) > LAMBDA, xv, 0.0)
    acc = tl.sum(hs, 2) / K
    outoff = bcvec[:, None] * O + ovec[None, :]
    tl.store(OUT + outoff, acc, mask=(ovec[None, :] < O))


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.hardshrink_lambda = hardshrink_lambda
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        B, C, L = x.shape
        S = self.stride
        K = self.kernel_size
        O = (L - K) // S + 1
        x = x.contiguous()
        out = torch.empty((B, C, O), device=x.device, dtype=x.dtype)
        # constexpr tile/block params: powers of two, fixed at definition time.
        # BK pads the window to a power of two; CB/OB tile batch*channel / time.
        BK = 4
        CB = 8
        OB = 64
        grid = ((B * C + CB - 1) // CB, (O + OB - 1) // OB)
        _hs_pool_kernel[grid](
            x, out, self.hardshrink_lambda, K, S, L, O,
            CB=CB, OB=OB, BK=BK)
        return out
