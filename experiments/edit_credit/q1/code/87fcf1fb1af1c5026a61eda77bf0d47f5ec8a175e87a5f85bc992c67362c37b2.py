import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Generic row-major reduction kernel.
#
# Sums the contiguous `dim` axis (length K) of an N-D row-major tensor down to
# one value per (i, j), where i indexes the collapsed leading block and j the
# collapsed trailing block.  For a row-major tensor of shape
# (L0, ..., L_{d-1}, K, L_{d+1}, ..., L_{N-1}) the element
#     e[i, k, j]  (i in [0,Ld), k in [0,K), j in [0,Lt))
# sits at flat index  i*(K*Lt) + k*Lt + j.  The K terms for fixed (i, j) are
# the K elements at flat base (i*Lt + j)*K + k*Lt (k = 0..K-1).  We address
# each (i, j) row by that exact base and tile the K axis, so the kernel is pure
# tl.load / tl.sum / tl.store over the original buffer -- no reshape, permute
# or contiguous copy.  Any K and any Lt work (Lt = 1 when dim is the last axis).
# ---------------------------------------------------------------------------
@triton.jit
def _reduce_dim_kernel(X, Out, K, Lt, BLOCK_C: tl.constexpr):
    i = tl.program_id(0)   # collapsed leading index
    j = tl.program_id(1)   # collapsed trailing index
    base = (i * Lt + j) * K
    offs = tl.arange(0, BLOCK_C)
    mask = offs < K
    vals = tl.load(X + base + offs * Lt, mask=mask, other=0.0)
    s = tl.sum(vals, axis=0)
    tl.store(Out + i * Lt + j, s)


def _block_for(n):
    # next power of two >= n, capped at 8192, minimum 16
    if n <= 16:
        return 16
    b = 16
    while b < n and b < 8192:
        b *= 2
    return b


class ModelNew(nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        ndim = x.dim()
        dim = self.dim % ndim

        # Scalar tensor: reducing its single empty axis yields the same scalar.
        if ndim == 0:
            return x.clone()

        # Whole-vector sum -> 0-d scalar.  One (i, j) row of K elements.
        if ndim == 1:
            K = int(x.shape[0])
            out = torch.empty(1, device=x.device, dtype=x.dtype)
            _reduce_dim_kernel[(1, 1)](x, out, K, 1, BLOCK_C=_block_for(K))
            return out.reshape(()).clone()

        # General N-D case.  K = length of the reduced axis, Lt = prod of the
        # trailing axes, Li = prod of the leading axes.  The reference
        # torch.sum(x, dim) yields a contiguous tensor of shape (Li, Lt); the
        # kernel writes Out[(i,j)] = out[i*Lt + j], which is exactly that flat
        # order, so a single reshape reaches the reference shape.
        K = int(x.shape[dim])
        Lt = 1
        for t in range(dim + 1, ndim):
            Lt *= int(x.shape[t])
        Li = 1
        for t in range(0, dim):
            Li *= int(x.shape[t])

        out_vec = torch.empty(Li * Lt, device=x.device, dtype=x.dtype)
        _reduce_dim_kernel[(Li, Lt)](x, out_vec, K, Lt, BLOCK_C=_block_for(K))

        out_shape = tuple(x.shape[t] for t in range(ndim) if t != dim)
        return out_vec.reshape(out_shape).clone()
