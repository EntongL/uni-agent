import math
import torch
import triton
import triton.language as tl


# Vectorized in-register bitonic sort of a 1D fp tensor of length N (power of 2),
# producing ascending order. Pure tl tensor ops (reshape/permute/split/join/where).
# N, LOGN are constexpr params; loops use tl.static_range so _ks/_js (and derived
# k,j,G,kper) are compile-time constants. No re-annotated constexpr names in loop body.
@triton.jit
def _bitonic_asc(X, N: tl.constexpr, LOGN: tl.constexpr):
    for _ks in tl.static_range(1, LOGN + 1):
        k = 1 << _ks
        for _js in tl.static_range(_ks - 1, -1, -1):
            j = 1 << _js
            G = N // (2 * j)
            # A[g,h,t] flat = g*2j + h*j + t ; pair (g,0,t) with (g,1,t)
            A = tl.reshape(X, (G, 2, j))
            B = tl.permute(A, (0, 2, 1))  # B[g,t,h] = A[g,h,t]
            a, b = tl.split(B)            # a[g,t]=A[g,0,t]; b[g,t]=A[g,1,t]
            grp = tl.arange(0, G)
            kper = k // (2 * j)
            kblk = grp // kper
            up = (kblk % 2) == 0
            up_b = tl.reshape(up, (G, 1))
            a_new = tl.where(up_b, tl.minimum(a, b), tl.maximum(a, b))
            b_new = tl.where(up_b, tl.maximum(a, b), tl.minimum(a, b))
            C = tl.join(a_new, b_new)     # C[g,t,0]=a_new, C[g,t,1]=b_new  (G,j,2)
            D = tl.permute(C, (0, 2, 1))  # D[g,h,t]  (G,2,j)
            X = tl.reshape(D, (N,))
    return X


@triton.jit
def _sort_rows_kernel(X_ptr, OUT_ptr, M, N: tl.constexpr, LOGN: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    base = X_ptr + row * N
    vals = tl.load(base + offs)
    svals = _bitonic_asc(vals, N, LOGN)
    obase = OUT_ptr + row * N
    tl.store(obase + offs, svals)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, weight_shape):
        super(ModelNew, self).__init__()
        self.weight = torch.nn.Parameter(torch.randn(*weight_shape))
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        M = shape[0]
        N = shape[1]
        LOGN = int(round(math.log2(N)))
        out = torch.empty_like(x)
        _sort_rows_kernel[(M,)](x, out, M, N=N, LOGN=LOGN)
        return out
