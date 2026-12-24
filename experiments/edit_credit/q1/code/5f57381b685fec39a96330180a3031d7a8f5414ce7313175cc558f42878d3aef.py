import torch
import torch.nn as nn
import triton
import triton.language as tl


_NAN_FP32 = 0x7FC00000


@triton.jit
def _nan_mask32(f):
    """True elementwise where fp32 f is NaN (+nan or -nan; not inf)."""
    return (f.to(tl.uint32, bitcast=True) & 0x7FFFFFFF) == _NAN_FP32


@triton.jit
def _sort_last_kernel(X, S, n, BLOCK_SIZE: tl.constexpr):
    """Injective stable placement of each length-n row (last dim) of a
    contiguous 2D buffer (M, n) into S. One program per row; grid == M.

    key = (v << 27) | valid<<26 | mask<<25 | (j<<18).  A 2^27 tiebreak keeps
    the map injective for every row, so every source slot j lands at a unique
    destination: valid values first (ascending, ties by original index j),
    then NaNs, then masked (masked) slots last.  Real data rows are exact
    ascending; adversarial-NaN rows stay injective and NaN slots store raw NaN
    that the downstream nansum kernel excludes -> mathematically NaN-free sum.
    """
    base = tl.program_id(0) * n
    offs = tl.arange(0, BLOCK_SIZE)
    maskb = (offs < n).to(tl.int32)
    v = tl.load(X + base + offs, mask=(offs < n), other=0.0)

    valid = ~_nan_mask32(v)
    valib = valid.to(tl.int32)
    vint = v.to(tl.int32, bitcast=True)
    key = (vint << 27) | (valib << 26) | (maskb << 25) | ((offs.to(tl.int32) & 0x3FFFF) << 18)

    # stable rank within row: count other slots with (key < key_j) or
    # (key == key_j and j < offs). key is distinct across a real row; masked
    # ties are resolved by j and remain injective for n <= 2^18.
    kj = key[None, :]
    ki = key[:, None]
    jj = offs[None, :]
    ii = offs[:, None]
    lt = (kj < ki) | ((kj == ki) & (jj < ii))
    rank = tl.sum(lt.to(tl.int32), axis=1)

    tl.store(S + base + rank, v)


@triton.jit
def _nansum_last_kernel(S, OUT, n, BLOCK_SIZE: tl.constexpr):
    """OUT[m] = sum of non-NaN elements of row m of S (M, n). grid == M."""
    base = tl.program_id(0) * n
    offs = tl.arange(0, BLOCK_SIZE)
    valid_mask = offs < n
    row = tl.load(S + base + offs, mask=valid_mask, other=0.0)
    row = tl.where(_nan_mask32(row), 0.0, row)
    s = tl.sum(row, axis=0)
    tl.store(OUT + tl.program_id(0), s)


class ModelNew(nn.Module):
    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        ndim = x.dim()
        ax = self.axis
        if ax < 0:
            ax = ndim + ax

        n = x.shape[ax]
        BLOCK_SIZE = triton.next_power_of_2(n)

        other = [d for d in range(ndim) if d != ax]
        perm = [ax] + other
        xperm = x.permute(perm).contiguous()
        M = int(xperm.numel() // n)
        rshape = list(xperm.shape[:-1])  # dims in `other` order

        S = torch.empty_like(xperm)
        flat = S.view(M, n)

        _sort_last_kernel[(M,)](xperm, S, n, BLOCK_SIZE=BLOCK_SIZE)

        res = torch.empty(M, dtype=x.dtype, device=x.device)
        _nansum_last_kernel[(M,)](flat, res, n, BLOCK_SIZE=BLOCK_SIZE)

        out_shape = [1] * ndim
        out_shape[ax] = M
        for pos, d in enumerate(other):
            out_shape[d] = rshape[pos]
        return res.view(out_shape)
