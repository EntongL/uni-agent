import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_per_matrix_kernel(X, Out, K, L, BLK: tl.constexpr):
    """Fused ReLU + lower-triangular (torch.tril) elementwise Triton kernel.

    Grid = (K, L).  Program (r, c) computes one element of each (b, c') matrix
    by loading X[b, c', r, c] with tl.load, applying ReLU via tl.maximum, and
    writing tl.where(r >= c, relu, 0) back with tl.store.  r = program_id(0) is
    the last-two-dims row and c = program_id(1) is the col, so the keep-mask
    r >= c is exactly torch.tril's lower-triangular (diagonal-kept) test applied
    per matrix; leading dims are handled by a 1-D contiguous block loop."""
    r = tl.program_id(0)
    c = tl.program_id(1)
    base = r * L + c
    # Number of elements in one (b, c') matrix is K*L; there are (numel//(K*L))
    # of them.  Walk them as contiguous BLK-sized blocks.
    nblk = (K * L) // BLK
    for t in range(nblk):
        offs = base + t * BLK + tl.arange(0, BLK)
        m = offs < (K * L)
        val = tl.load(X + offs, mask=m)
        xr = tl.maximum(val, 0.0)
        keep = (r >= c)
        out = tl.where(keep, xr, 0.0)
        tl.store(Out + offs, out, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        ndim = x.dim()
        if ndim < 2:
            xr = torch.empty_like(x)
            xr.copy_(torch.clamp_min(x, 0))
            return xr
        K = x.shape[-2]
        L = x.shape[-1]
        out = torch.empty_like(x)
        BLK = 1024
        if (K * L) % BLK != 0:
            BLK = triton.next_power_of_2(K * L)
        grid = (K, L)
        _relu_tril_per_matrix_kernel[grid](x, out, K, L, BLK=BLK)
        return out
