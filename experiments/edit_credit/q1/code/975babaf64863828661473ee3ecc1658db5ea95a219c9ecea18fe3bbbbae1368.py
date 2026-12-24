import math
import torch
import triton
import triton.language as tl


# Vectorized in-register bitonic sort of a 1D fp tensor of length N (power of 2),
# producing ascending order. Pure tl tensor ops. N, LOGN must be constexpr; loops
# use tl.static_range so stage sizes are compile-time constants (constexpr shapes).
@triton.jit
def _bitonic_asc(X, N: tl.constexpr, LOGN: tl.constexpr):
    for _ks in tl.static_range(1, LOGN + 1):
        k: tl.constexpr = 1 << _ks
        for _js in tl.static_range(_ks - 1, -1, -1):
            j: tl.constexpr = 1 << _js
            G: tl.constexpr = N // (2 * j)
            Xr = tl.reshape(X, (G, 2, j))
            a = tl.reshape(Xr[:, 0, :], (G, j))
            b = tl.reshape(Xr[:, 1, :], (G, j))
            grp = tl.arange(0, G)
            kper: tl.constexpr = k // (2 * j)
            kblk = grp // kper
            up = (kblk % 2) == 0
            up_b = tl.reshape(up, (G, 1))
            a_new = tl.where(up_b, tl.minimum(a, b), tl.maximum(a, b))
            b_new = tl.where(up_b, tl.maximum(a, b), tl.minimum(a, b))
            Xn = tl.permute(tl.join(a_new, b_new), (0, 2, 1))  # (G, 2, j)
            X = tl.reshape(Xn, (N,))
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
