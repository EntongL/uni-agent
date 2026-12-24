import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _norm_argmin_kernel(x_ptr, out_ptr, p, N):
    # One program per row. Scalar element loop => no 2-D tiles, so every
    # loop-carried value keeps a single shape (no broadcast surprises).
    r = tl.program_id(0)
    base = x_ptr + r * N

    # ---- Pass 1: S = sum(|x|^p) over the row. |x|^p = exp(p*ln|x|); ln(0)=-inf -> 0.
    S = 0.0
    for i in range(0, N):
        xi = tl.load(x_ptr + r * N + i)
        xi = tl.where(i < N, xi, 0.0)
        axi = tl.abs(xi)
        lxi = tl.log(axi)
        lxi = tl.where(axi > 0, lxi, float('-inf'))
        axip = tl.exp(p * lxi)
        S += axip

    # ---- normalization constant C = S**(1/p) = exp(ln(S)/p) ----
    C = 1.0
    if S > 0:
        C = tl.exp(tl.log(S) / p)

    # ---- Pass 2: normalized value in-register, first-min (torch.argmin) ----
    best = float('inf')
    besti = 0
    for i in range(0, N):
        xi = tl.load(x_ptr + r * N + i)
        xi = tl.where(i < N, xi, 0.0)
        axi = tl.abs(xi)
        xn = tl.where(axi > 0, axi / C, 0.0)
        xn = tl.where(xi < 0, -xn, xn)
        xn = tl.where(i < N, xn, float('inf'))
        if xn < best:
            best = xn
            besti = i

    tl.store(out_ptr + r, besti)


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B,), dtype=torch.int64, device=x.device)
        _norm_argmin_kernel[(B,)](x, out, self.p, N)
        return out
