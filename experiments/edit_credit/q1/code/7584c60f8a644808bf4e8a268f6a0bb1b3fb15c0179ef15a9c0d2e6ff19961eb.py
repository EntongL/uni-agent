import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_kernel(X, OUT, total, M, C, BLK: tl.constexpr):
    """Compute torch.tril(torch.relu(x)) fully in Triton.

    x is a contiguous tensor whose last two dims form square MxM matrices
    (row index r, col index c, c in [0, C), r in [0, M)). For ndim > 2 the
    batch strides are all divisible by M*M, so every flat offset shares one
    (r, c) within its matrix. torch.tril keeps the element iff r >= c
    (diagonal kept). Each program loads a contiguous tile of X, applies ReLU
    and the tril keep-mask, and stores the result to OUT."""
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    valid = offs < total
    # guard all arithmetic so masked lanes never divide by zero / OOB
    safe = tl.where(valid, offs, 0)
    x = tl.load(X + safe, mask=valid, other=0.0)
    xv = tl.maximum(x, 0.0)
    mc = tl.where(valid, M * C, 1)
    r = (safe // C) % M
    c = safe % C
    keep = (r >= c) & valid
    y = tl.where(keep, xv, 0.0)
    tl.store(OUT + offs, y, mask=valid)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        nd = x.dim()
        if nd >= 2:
            M = x.shape[-2]
            C = x.shape[-1]
        else:
            M = x.shape[-1]
            C = 1
        total = x.numel()
        if total == 0:
            return out
        BLK = 1024
        grid = (triton.cdiv(total, BLK),)
        _relu_tril_kernel[grid](x, out, total, M, C, BLK=BLK)
        return out
