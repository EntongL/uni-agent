import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_argmin_kernel(X, OUT, M, p,
                             BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * M
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    x = tl.load(X + base + offs, mask=mask, other=0.0)

    # Clean fp32 |x|^p built only via 0.0-else tl.where (no x<0 / -1.0-else
    # select), avoiding the NPU backend's fp64-isnan lowering of those ops.
    xp = tl.where(x > 0, x, 0.0)
    xn = tl.where(x < 0, -x, 0.0)
    xp = tl.exp2(tl.log2(tl.maximum(xp, 1e-45)) * p)
    xn = tl.exp2(tl.log2(tl.maximum(xn, 1e-45)) * p)
    ap = tl.sum(xp)
    an = tl.sum(xn)

    # sign-preserving p-norm = sign(ap - an) * (ap / an), all clean fp32 ops.
    sgn = 1.0 - 2.0 * tl.where(an >= ap, 1.0, 0.0)
    mag = tl.exp2(tl.log2(tl.maximum(ap, 1e-45)) - tl.log2(tl.maximum(an, 1e-45)))
    nrm = sgn * mag

    # normalized vector (torch F.normalize sign-preserving: x / nrm)
    xn2 = x / nrm

    # argmin over dim=1 (first index on ties, matching torch)
    neg = -xn2
    posneg = tl.where(mask, neg, 0.0)
    best = tl.maximum(tl.max(posneg), 0.0)
    is_min = (neg == best) & mask
    best_idx = tl.sum(tl.where(is_min, offs.to(tl.float32), 0.0))
    tl.store(OUT + row, best_idx.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x.reshape(x.shape[0], -1)
        R, M = x2.shape
        out = torch.empty((R,), device=x.device, dtype=torch.int64)
        BLOCK_SIZE = triton.next_power_of_2(max(M, 1))
        _normalize_argmin_kernel[(R,)](x2, out, M, float(self.p), BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return [2.0]
