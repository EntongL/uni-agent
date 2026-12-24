import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _B0_fresh_4tile_kernel(
    xp, op, C, L, Lh,
    K: tl.constexpr, R: tl.constexpr, CROW: tl.constexpr,
):
    rr = tl.arange(0, R)
    cc = tl.arange(0, CROW)
    rrow0 = tl.program_id(0) * R
    ccol0 = tl.program_id(1) * CROW
    rcv = (cc < C)[:, None]
    rmask = (rrow0 + rr) < Lh
    mask2d = rmask[None, :] & rcv
    inb = ((rrow0 + rr)[None, :] * L + (ccol0 + cc)[:, None] * Lh)
    obb = ((rrow0 + rr)[None, :] * Lh + (ccol0 + cc)[:, None] * Lh)
    xe0 = tl.load(xp + inb, mask=mask2d, other=0.0)
    xo0 = tl.load(xp + inb + 1, mask=mask2d, other=0.0)
    m0 = (xe0 + xo0) * 0.5
    a3 = m0 * m0 * m0
    th0 = tl.sigmoid(1.5957691216057308 * (m0 + 0.044715 * a3))
    tl.store(op + obb, 0.5 * m0 * (1.0 + th0), mask=mask2d)
    xe1 = tl.load(xp + inb + K, mask=mask2d, other=0.0)
    xo1 = tl.load(xp + inb + K + 1, mask=mask2d, other=0.0)
    m1 = (xe1 + xo1) * 0.5
    a3 = m1 * m1 * m1
    th1 = tl.sigmoid(1.5957691216057308 * (m1 + 0.044715 * a3))
    tl.store(op + obb + K, 0.5 * m1 * (1.0 + th1), mask=mask2d)
    xe2 = tl.load(xp + inb + (K + K), mask=mask2d, other=0.0)
    xo2 = tl.load(xp + inb + (K + K) + 1, mask=mask2d, other=0.0)
    m2 = (xe2 + xo2) * 0.5
    a3 = m2 * m2 * m2
    th2 = tl.sigmoid(1.5957691216057308 * (m2 + 0.044715 * a3))
    tl.store(op + obb + (K + K), 0.5 * m2 * (1.0 + th2), mask=mask2d)
    xe3 = tl.load(xp + inb + (K + K + K), mask=mask2d, other=0.0)
    xo3 = tl.load(xp + inb + (K + K + K) + 1, mask=mask2d, other=0.0)
    m3 = (xe3 + xo3) * 0.5
    a3 = m3 * m3 * m3
    th3 = tl.sigmoid(1.5957691216057308 * (m3 + 0.044715 * a3))
    tl.store(op + obb + (K + K + K), 0.5 * m3 * (1.0 + th3), mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        if x.dim() != 3:
            return torch.nn.functional.gelu(torch.nn.functional.avg_pool1d(x.contiguous(), 2, 2))
        x = x.contiguous()
        N, C, L = x.shape
        Lh = L // 2
        if Lh == 0:
            return torch.empty((N, C, 0), device=x.device, dtype=x.dtype)
        op = torch.empty((N, C, Lh), device=x.device, dtype=x.dtype)
        if Lh % 512 == 0 and C % 16 == 0:
            K = 512
            R = 32
            CROW = 16
            grid = (Lh // R, C // CROW, N)
            for n in range(N):
                _B0_fresh_4tile_kernel[grid[:2]](x[n], op[n], C, L, Lh, K=K, R=R, CROW=CROW)
        else:
            for n in range(N):
                xn = x[n]
                on = op[n]
                for cc in range(C):
                    xe_t = xn[cc, 0::2]
                    xo_t = xn[cc, 1::2]
                    m = (xe_t + xo_t) * 0.5
                    on[cc] = 0.5 * m * (1.0 + torch.sigmoid(1.5957691216057308 * (m + 0.044715 * m * m * m)))
        return op
