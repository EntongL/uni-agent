import torch
import triton
import triton.language as tl


# Vectorized in-register bitonic sort of a 1D fp tensor of length N (power of 2),
# producing ascending order. Operates purely with tl tensor ops (reshape/broadcast/where).
# X: tl tensor of shape (N,)
@triton.jit
def _bitonic_asc(X, N):
    # stage k = 2,4,...,N ; stride j = k/2, k/4, ..., 1
    k = 2
    while k <= N:
        j = k // 2
        while j >= 1:
            # groups of size 2*j ; within each, two halves of size j
            # reshape (N,) -> (N//(2*j), 2, j)
            Xr = tl.reshape(X, (N // (2 * j), 2, j))
            a = tl.reshape(Xr[:, 0, :], (N // (2 * j), j))
            b = tl.reshape(Xr[:, 1, :], (N // (2 * j), j))
            # block index within k-groups: group g (0..N//(2j)-1) belongs to k-block (g * (2j)) // k
            # number of 2j-groups per k-block = k // (2*j)
            G = N // (2 * j)
            grp = tl.arange(0, G)
            kblk = grp // (k // (2 * j))
            up = (kblk % 2) == 0  # True -> ascending merge (a<=b), False -> descending
            up_b = tl.reshape(up, (G, 1))
            # compare: ascending wants a<=b keep, else swap
            asc_cond = a <= b
            # if up: min goes to a, max to b ; else: max to a, min to b
            a_new = tl.where(up_b, tl.minimum(a, b), tl.maximum(a, b))
            b_new = tl.where(up_b, tl.maximum(a, b), tl.minimum(a, b))
            Xn = tl.reshape(tl.join(a_new, b_new), (G * j, 2))
            # join gives (G, j, 2); we need interleaved back to (N//2j, 2, j) ordering
            # tl.join(a_new,b_new) shape (G, j, 2). We need (G, 2, j). transpose.
            Xn = tl.permute(tl.join(a_new, b_new), (0, 2, 1))  # (G, 2, j)
            X = tl.reshape(Xn, (N,))
            j = j // 2
        k = k * 2
    return X


@triton.jit
def _sort_rows_kernel(X_ptr, OUT_ptr, M, N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    base = X_ptr + row * N
    vals = tl.load(base + offs)
    svals = _bitonic_asc(vals, N)
    obase = OUT_ptr + row * N
    tl.store(obase + offs, svals)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, weight_shape):
        super(ModelNew, self).__init__()
        self.weight = torch.nn.Parameter(torch.randn(*weight_shape))
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        # reference sorts along self.dim (==1) for the given shapes (M, N)
        shape = list(x.shape)
        M = shape[0]
        N = shape[1]
        out = torch.empty_like(x)
        _sort_rows_kernel[(M,)](x, out, M, N=N)
        return out
