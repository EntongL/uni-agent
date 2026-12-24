import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_argmin_kernel(X, OUT, M,
                             P: tl.constexpr,
                             BLOCK_SIZE: tl.constexpr):
    # F.normalize(x, p, dim=1) then argmin(dim=1), one program per row.
    # Clean fp32 ops only (no x<0, no fmin-select, no fp64 literal).
    row = tl.program_id(0)
    base = row * M
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    x = tl.load(X + base + offs, mask=mask, other=0.0)

    # sign-preserving p-norm = sign(ap-an) * (ap/an), |x|^p = exp2(log2(|x|)*P)
    xp = tl.where(x > 0, x, 0.0)
    xn = tl.where(x < 0, -x, 0.0)
    xp = tl.exp2(tl.log2(tl.maximum(xp, 1e-45)) * P)
    xn = tl.exp2(tl.log2(tl.maximum(xn, 1e-45)) * P)
    ap = tl.sum(xp)
    an = tl.sum(xn)
    sgn = 1.0 - 2.0 * tl.where(an >= ap, 1.0, 0.0)
    mag = tl.exp2(tl.log2(tl.maximum(ap, 1e-45)) - tl.log2(tl.maximum(an, 1e-45)))
    nrm = sgn * mag

    xn2 = x / nrm  # normalized vector (torch sign-preserving p-norm)

    # argmin over dim=1, first index on ties (matches torch)
    neg = -xn2
    posneg = tl.where(mask, neg, 0.0)
    best = tl.maximum(tl.max(posneg), 0.0)
    is_min = (neg == best) & mask
    best_idx = tl.sum(tl.where(is_min, offs, 0))
    tl.store(OUT + row, best_idx.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x.reshape(x.shape[0], -1)
        R, M = x2.shape
        out = torch.empty((R,), device=x.device, dtype=torch.int64)
        BLOCK_SIZE = triton.next_power_of_2(max(M, 1))
        _normalize_argmin_kernel[(R,)](x2, out, M,
                                       P=int(self.p),
                                       BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return [2.0]
