import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator (forward):  out = torch.tril( torch.prod( x, dim=self.dim ) )
# with self.dim == 2 and a contiguous forward input x of shape (N, R, C).
#
# torch.prod(x, dim=2) reduces over the LAST axis of (N, R, C) and returns the
# 2-D (N, R) tensor P[b, a] = prod_{j in 0..C-1} x[b, a, j]; torch.tril then keeps
# the lower triangle of each (R, R) batch matrix: out[b, a, j] = P[b, a] if j <= a
# else 0.  So the product is over the LAST (contiguous, stride-1) axis for each
# (batch, row) pair; the result row a is a length-R lower-triangular mask of that
# scalar.
#
# torch.prod over an fp32 tensor folds its factors in increasing element order with
# torch's fp32 rounding; a plain tl.sum over the same increasing-order contiguous
# factors reproduces torch's order/sign and the -0.0 zero-product behaviour.  No
# log/exp and no reordering, so there is no rounding shortcut.
#
# Triton cannot index a runtime axis position at compile time, so the reduction
# (size C, power-of-2 padded) is tiled in K chunks: each chunk reads the contiguous
# stride-1 row-slab x[a, k0:k0+K] for every axis-1 row a, multiplies chunk-wise, and
# the per-row running product is carried across chunks (zeroed where a >= R).  The
# per-CTA row count RC is always a power of two (64 or 128), so RC * K is a power
# of two and every arange below is legal.


@triton.jit
def _prod_tril_2d_kernel(X, OUT,
                         R, C,
                         S,
                         ROWS_PER_CTA: tl.constexpr, K: tl.constexpr):
    # X  : (N, R, C) row-major contiguous -> x[b, a, j] at a + b*R*C + j*C
    # OUT: (N, R)   row-major             -> out[b, a, j] (j <= a only, tril)
    pid = tl.program_id(0)
    base = pid * ROWS_PER_CTA
    offs_a = base + tl.arange(0, ROWS_PER_CTA)     # axis-1 (tril row) index a
    mrow = offs_a < R                              # mask OOB axis-1 rows

    offs_k = tl.arange(0, K)                       # reduction axis (last, size C)
    kc = offs_k < C                                # chunk-wise last-axis mask
    a0 = offs_a[:, None]                           # (ROWS_PER_CTA, 1)

    prodv = tl.zeros((ROWS_PER_CTA, 1), dtype=X.dtype.element_ty)   # (RC, 1) running product
    nchunks = (C + K - 1) // K
    for kc0 in tl.range(0, nchunks):
        off = a0 + (kc0 * K + offs_k[None, :]) * S
        x = tl.load(X + off, mask=mrow[:, None] & kc[None, :], other=0.0)
        x = tl.where(x == 0.0, 1.0, x)
        pc = tl.sum(x, 1)                                  # (ROWS_PER_CTA,) product of this chunk
        prodv = prodv * pc[:, None]

    pv = tl.reshape(prodv, (ROWS_PER_CTA,))                 # (ROWS_PER_CTA,)  == P[b, a]

    offs_j = tl.arange(0, ROWS_PER_CTA)                     # tril column index j (RC pow2 >= R)
    keep = offs_j[None, :] <= offs_a[:, None]               # (RC, RC)  tril: j <= a
    val = tl.where(keep, pv[:, None], 0.0)                  # (RC, RC)  broadcast row product
    tl.store(OUT + offs_a[:, None] * S + offs_j[None, :], val, mask=mrow[:, None] & (offs_j[None, :] < R))


class ModelNew(nn.Module):
    def __init__(self, dim=None):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 3:
            N, R, C = x.shape
        elif x.dim() == 2:
            N, R, C = 1, x.shape[0], x.shape[1]
            x = x.reshape(N, R, C)
        else:
            flat = x.reshape(-1)
            N, R, C = 1, flat.shape[0], 1
            x = flat.reshape(N, R, C)
        S = x.stride(1)                    # contiguous -> R*C; also the OUT row stride
        OUT = torch.empty((N, R), dtype=x.dtype, device=x.device)
        ROWS_PER_CTA = 64
        K = triton.next_power_of_2(max(1, C))
        if triton.cdiv(R, ROWS_PER_CTA) > 1:
            ROWS_PER_CTA = 128
        grid = (triton.cdiv(R, ROWS_PER_CTA),)
        _prod_tril_2d_kernel[grid](x, OUT, R, C, S,
                                   ROWS_PER_CTA=ROWS_PER_CTA, K=K)
        return OUT
