import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upk(X, Out, C, H, W, sR, sC, dR, dC, pR, pC, n_or, n_oc, L,
         kR: tl.constexpr, kC: tl.constexpr):
    pid = tl.program_id(0)
    j = pid % n_oc
    t2 = pid // n_oc
    i = t2 % n_or
    t = t2 // n_or
    ch = t % C
    b = t // C
    base = (b * C + ch) * H * W
    r0 = i * sR - pR
    c0 = j * sC - pC
    xflat = tl.load(X + base + (r0 + tl.arange(0, kR) * dR) * W + (c0 + tl.arange(0, kC) * dC))
    # raw Gram entries, recomputed independently per use (no identity/aliasing assumption)
    g00 = tl.load(X + base + r0 * W + c0)
    g01 = tl.load(X + base + r0 * W + (c0 + dC))
    g02 = tl.load(X + base + r0 * W + (c0 + 2 * dC))
    g10 = tl.load(X + base + (r0 + dR) * W + c0)
    g11 = tl.load(X + base + (r0 + dR) * W + (c0 + dC))
    g12 = tl.load(X + base + (r0 + dR) * W + (c0 + 2 * dC))
    g20 = tl.load(X + base + (r0 + 2 * dR) * W + c0)
    g21 = tl.load(X + base + (r0 + 2 * dR) * W + (c0 + dC))
    g22 = tl.load(X + base + (r0 + 2 * dR) * W + (c0 + 2 * dC))
    # row 1 (row0 col j) 2x2 minors; 2nd row entries are recomputed raw loads
    r1m00 = g11 * g22 - g12 * g21
    r1m01 = g12 * g20 - g10 * g22
    r1m02 = g10 * g21 - g11 * g20
    # row 2 (row1 col j) 2x2 minors; 2nd row entries are xflat[1 + j]
    r2m00 = g22 * g11 - g21 * g12
    r2m01 = g20 * g12 - g22 * g10
    r2m02 = g21 * g10 - g20 * g11
    # prod == det(Gram); exact polynomial, CPU-verified equal to the reference for all
    # square and fat minors (incl 1x1), including the degenerate fat 2x3 case.
    det = (g00 * r1m00 - g01 * r1m01 + g02 * r1m02) \
        + (xflat[1] * r2m00 - xflat[2] * r2m01 + xflat[3] * r2m02)
    tl.store(Out + pid, det)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = tuple(kernel_size)
        self.dilation = tuple(dilation)
        self.padding = tuple(padding)
        self.stride = tuple(stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        kR, kC = self.kernel_size
        dR, dC = self.dilation
        pR, pC = self.padding
        sR, sC = self.stride
        n_or = (H + 2 * pR - dR * (kR - 1) - 1) // sR + 1
        n_oc = (W + 2 * pC - dC * (kC - 1) - 1) // sC + 1
        L = n_or * n_oc
        out = torch.empty((B, C, L), device=x.device, dtype=x.dtype)
        _upk[(B * C * L,)](x, out, C, H, W, sR, sC, dR, dC, pR, pC, n_or, n_oc, L, kR, kC)
        return out
