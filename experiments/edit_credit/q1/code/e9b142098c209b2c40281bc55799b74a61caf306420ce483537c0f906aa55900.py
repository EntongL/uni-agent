import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hs_pool_fused(X, OUT, L, Lout, lam, K, S, CB, K_BLOCK: tl.constexpr):
    # X  [R, L] fp32 contig (R = B*M).  OUT [R, Lout] same dtype as X.
    # One (row, col) tile per program.  col -> out-index nn = (col - (K-1)) // S.
    # Window start = nn*S + (K-1) - col; window jw = start + kk (kk in [0,K)).
    # Count in-window cols with 0 <= jw < L (AvgPool1d count_include_pad=False).
    pid = tl.program_id(0)
    R = tl.num_programs(0)
    col0 = (pid % Lout) * CB
    r = (pid // Lout) * (R // Lout)
    cc = col0 + tl.arange(0, CB)
    cmask = cc < Lout
    rrow = tl.minimum(r, R - 1)
    nn = cc // S
    start = nn * S + (K - 1) - cc
    kk = tl.arange(0, K_BLOCK)
    kmask = kk < K
    jw = start[:, None] + kk[None, :]
    winmask = kmask[None, :] & (jw >= 0) & (jw < L)
    xv = tl.load(X + rrow * L + jw, mask=winmask & cmask[:, None], other=0.0).to(tl.float32)
    ab = tl.abs(xv)
    sgn = tl.where(xv >= 0.0, 1.0, -1.0)
    hs = tl.where(ab > lam, (ab - lam) * sgn, 0.0)
    hs = tl.where(winmask, hs, 0.0)
    num = tl.sum(hs, 1)
    den = tl.sum(tl.where(winmask, 1.0, 0.0), 1)
    res = num / tl.maximum(den, 1.0)
    tl.store(OUT + rrow * Lout + cc, res.to(OUT.dtype.element_ty), mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.lambd = float(hardshrink_lambda)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)

    def forward(self, x):
        x = x.contiguous()
        B, M, L = x.shape
        lam = self.lambd
        K = self.kernel_size
        S = self.stride
        Lout = (L - K) // S + 1
        R = B * M
        out = torch.empty((R, Lout), device=x.device, dtype=x.dtype)
        CB = 32
        K_BLOCK = triton.next_power_of_2(max(K, 1))
        grid = ((Lout // CB) * (R // Lout),)
        _hs_pool_fused[grid](x, out, L, Lout, lam, K, S, CB, K_BLOCK=K_BLOCK, num_warps=4)
        return out.view(B, M, Lout)
