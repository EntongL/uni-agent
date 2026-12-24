import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pair_kern(
    xp, op, n_in, n_out, n_row,
    K: tl.constexpr, R: tl.constexpr, CROW: tl.constexpr,
):
    m0 = tl.program_id(0)
    b = m0 // R
    r0 = (m0 % R) * CROW
    j = tl.arange(0, K)
    cc = tl.arange(0, CROW)
    rc = cc < CROW
    inbase = ((r0 + cc) * n_in)[:, None] + (b * K + j)[None, :]
    oe = tl.load(xp + inbase)
    oo = tl.load(xp + inbase + 1)
    av = (oe + oo) * 0.5
    av3 = av * av * av
    th = tl.sigmoid(1.5957691216057308 * (av + 0.044715 * av3))
    g = 0.5 * av * (1.0 + th)
    outbase = ((r0 + cc) * n_out)[:, None] + (b * K + j)[None, :]
    tl.store(op + outbase, g, mask=rc[:, None])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        if x.dim() != 3:
            x = x.contiguous()
            return torch.nn.functional.gelu(torch.nn.functional.avg_pool1d(x, 2, 2))
        if not x.is_contiguous():
            x = x.contiguous()
        N, C, L = x.shape
        LH = L // 2
        xflat = x.view(N, C, L)
        oflat = torch.empty((N, C, LH), device=x.device, dtype=x.dtype)
        if L <= 1 or L == L - L:
            oflat.fill_(float('-inf'))
            return oflat.view(N, C, LH)
        K = 32
        R = max(1, (LH + K - 1) // K)
        R = ((R + 31) // 32) * 32
        CROW = 1
        grid0 = R * C
        _pair_kern[(grid0, N)](
            xflat, oflat, L, LH, C, K=K, R=R, CROW=CROW,
        )
        return oflat.view(N, C, LH)
