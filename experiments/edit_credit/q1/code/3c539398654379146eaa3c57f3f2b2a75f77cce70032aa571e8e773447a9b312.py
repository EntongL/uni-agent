import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_avgpool_gelu_kernel(
    xe_base,          # pre-offset flat fp32, x[0,c,2t]  c-major then t
    xo_base,          # pre-offset flat fp32, x[0,c,2t+1]
    obase,            # pre-offset flat fp32 out[0,c,t]
    n_c,              # 64 rows
    L_half,           # 512 runtime
    RSTEP: tl.constexpr,
    BROW: tl.constexpr,
    K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    c_lo = pid_m * RSTEP
    c_hi = tl.minimum(c_lo + RSTEP, n_c)
    rvec = tl.arange(0, BROW)
    jvec = tl.arange(0, K)
    for c in tl.range(c_lo, c_hi):
        d_c = c - c_lo
        rc = (d_c < BROW) & (c < c_hi)
        rbase = tl.where(rc, d_c, 0)
        rbase = tl.broadcast_to(rbase[None, :], (BROW, K))
        cbase = tl.where(rc, c, 0)
        cbase = tl.broadcast_to(cbase[:, None], (BROW, K))
        joff = jvec[None, :]
        xflat = cbase * L_half + joff
        xe = tl.load(xe_base + xflat)
        xo = tl.load(xo_base + xflat)
        mm = (xe + xo) * 0.5
        m3 = mm * mm * mm
        s = tl.sigmoid(1.5957691216057308 * (mm + 0.044715 * m3))
        y = 0.5 * mm * (1.0 + s)
        tl.store(obase + xflat, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C, L = x.shape
        L_half = L // 2
        xh = x.permute(0, 1, 2).contiguous().view(N, C, L_half, 2)
        xe = xh[:, :, :, 0]
        xo = xh[:, :, :, 1]
        out = torch.empty((N, C, L_half), device=x.device, dtype=x.dtype)
        outf = out.permute(0, 1, 2).contiguous()
        for n in range(N):
            xe2 = xe[n].view(C, L_half)
            xo2 = xo[n].view(C, L_half)
            of2 = outf[n].view(C, L_half)
            BROW = 32
            K = 16
            RSTEP = 2
            rows = (C + BROW - 1) // BROW
            M = rows * (C // RSTEP)
            _row_avgpool_gelu_kernel[(M,)](
                xe2, xo2, of2, C, L_half,
                RSTEP=RSTEP, BROW=BROW, K=K,
            )
        return out
