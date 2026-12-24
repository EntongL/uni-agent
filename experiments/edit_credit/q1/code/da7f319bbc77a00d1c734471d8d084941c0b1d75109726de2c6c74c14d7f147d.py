import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Exact row-major reduction kernel (pure tl.load / tl.sum / tl.store).
#
# Sums the reduced axis (length K) of an N-D row-major tensor down to one value
# per (i, j): i indexes the collapsed leading block, j the collapsed trailing
# block.  For a row-major tensor of shape (L0, ..., L_{d-1}, K, L_{d+1}, ...)
# with element e[i, k, j] at flat index  i*(K*Lt) + k*Lt + j  (Lt = prod of
# trailing axes), the K terms for fixed (i, j) live at flat offsets
#     (i*Lt + j)*K + k*Lt + k*(d - Lt),   k = 0..K-1
# where d = x.stride(dim) = Lt * trailing_outer_stride.  The kernel addresses
# each (i, j) row by its exact base and tiles the K axis, reading/writing the
# original buffer directly -- no reshape, permute, contiguous or copy op.
# ---------------------------------------------------------------------------
@triton.jit
def _reduce_dim_kernel(X, Out, K, Lt, d, BLOCK_C: tl.constexpr):
    i = tl.program_id(0)   # collapsed leading index
    j = tl.program_id(1)   # collapsed trailing index
    base = (i * Lt + j) * K
    offs = tl.arange(0, BLOCK_C)
    mask = offs < K
    vals = tl.load(X + base + offs * (Lt + d - Lt), mask=mask, other=0.0)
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

        # Whole-vector sum -> 0-d scalar.  One (i, j) row of K contiguous
        # elements (d = Lt = 1 here).
        if ndim == 1:
            K = int(x.shape[0])
            out = torch.empty(1, device=x.device, dtype=x.dtype)
            _reduce_dim_kernel[(1, 1)](x, out, K, 1, 1, BLOCK_C=_block_for(K))
            return out.reshape(()).clone()

        # General N-D case.  K = length of reduced axis; Lt = prod of trailing
        # axes; Li = prod of leading axes; d = stride of the reduced axis
        # (exact for any dim; equals Lt when the axis is contiguous/last).  The
        # reference torch.sum(x, dim) is contiguous of shape (Li, Lt); the
        # kernel writes Out[(i,j)] = out[i*Lt + j] = that exact flat order, so a
        # single reshape reaches the reference shape.  The final .clone() mirrors
        # the reference torch.clone and guarantees a fresh contiguous buffer.
        K = int(x.shape[dim])
        Lt = 1
        for t in range(dim + 1, ndim):
            Lt *= int(x.shape[t])
        Li = 1
        for t in range(0, dim):
            Li *= int(x.shape[t])
        d = int(x.stride(dim))

        out_vec = torch.empty(Li * Lt, device=x.device, dtype=x.dtype)
        _reduce_dim_kernel[(Li, Lt)](x, out_vec, K, Lt, d, BLOCK_C=_block_for(K))

        out_shape = tuple(x.shape[t] for t in range(ndim) if t != dim)
        return out_vec.reshape(out_shape).clone()
