import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused Hardshrink + AvgPool1d (no padding) in ONE Triton kernel, gather-free.
#   y = Hardshrink(x)                 (|v|>lambd ? v : 0)
#   out[p, l] = (1/KS) * sum_{k=0..KS-1} y[p, l*S + k]
#
# Each program handles a fixed output row window [lo, lo+BL) of one (batch p,
# channel c) and sums over the kernel taps with a FIXED-stride register gather:
#   tap k plane = row[:, l*S + k]  (fixed stride S within the loaded register
#   row), accumulated over k with tl.sum over the KBL axis. No tl.gather, so no
#   "index dim must match source dim" runtime assertion. No padding -> no
#   negative window columns -> masked-load OOB reads never fire -> no NaN.
#
# Layout: row (BC, KBL)  ->  reshape (BC, KS, BL)  ->  tl.sum axis 2 -> (BC, KS)
#         ->  reshape (BC, KS*BL)  ->  view (KS, BC, BL)  ->  transpose -> (BC, BL)
#         ->  tl.sum axis 0 -> (BC, BL) == per-output window sum over taps.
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
    l = pl * BL + tl.arange(0, BL)          # output positions
    cm = c < C
    lm = l < N
    valid = cm[:, None] & lm[None, :]

    # full input window of this output row tile: input cols [lo*S, lo*S+KBL)
    lo = pl * BL * S
    col = lo + tl.arange(0, KBL)
    lmcol = col < L
    m = cm[:, None] & lmcol[None, :]
    row = tl.load(X + pb * C * L + c[:, None] * L + col[None, :],
                  mask=m, other=0.0)
    # hardshrink: |v|>lambd ? v : 0   (OOB -> 0 -> 0)
    row = tl.where(tl.abs(row) > lambd, row, 0.0)

    # (BC, KS*BL) with element [c, k*BL + l] == y[c, lo + l*S + k]
    yrow = tl.reshape(row, (BC, KS, BL))
    # out[c, l] = sum over taps k
    acc = tl.sum(yrow, axis=2)            # (BC, KS)
    acc = tl.reshape(acc, (BC, KS * BL))  # [c, k*BL + l]
    acc = tl.reshape(acc, (KS, BC, BL))
    acc = tl.trans(acc, (1, 0, 2))        # (BC, KS, BL)
    out = tl.sum(acc, axis=0)             # (BC, BL)
    out = out / KS

    tl.store(OUT + pb * C * N + c[:, None] * N + l[None, :], out, mask=valid)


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
