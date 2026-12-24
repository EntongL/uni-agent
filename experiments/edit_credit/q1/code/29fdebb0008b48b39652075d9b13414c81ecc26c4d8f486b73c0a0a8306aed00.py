import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(X, OUT, N, ROWSTRIDE, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * ROWSTRIDE
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0)
    x = tl.where(mask, x, float("inf"))

    # For every in-row pair (j, l):
    #   less_l     += [x_j <  x_l]
    #   eq_before_l+= [x_j == x_l] * [j < l]
    # torch.argsort (ascending, stable) places element l at sorted position
    #   slot_l = #{j : x_j < x_l} + #{j < l : x_j == x_l}
    # and the output at that position is sin(l).
    less = tl.zeros((BLOCK_N,), dtype=x.dtype)
    eq_before = tl.zeros((BLOCK_N,), dtype=x.dtype)
    for j in tl.static_range(0, BLOCK_N):
        xj = tl.sum(tl.where(offs == j, x, 0.0))
        lt = (xj < x).to(x.dtype)
        less += lt
        eq_before += ((xj == x) & (j < offs)).to(x.dtype)
    slot = less + eq_before

    # Scatter sin(l) into out[slot_l] using a row-wise gather-free reduction:
    # out_j = sum_l sin(l) * [slot_l == j]; slot_l is a permutation so exactly
    # one term survives per j.
    out = tl.zeros((BLOCK_N,), dtype=x.dtype)
    for l in tl.static_range(0, BLOCK_N):
        sinl = tl.sin(tl.full((), l, dtype=x.dtype))
        sl = tl.sum(tl.where(offs == l, slot, 0.0))
        out += sinl * (sl == offs).to(x.dtype)

    tl.store(OUT + row * N + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        N = shape[-1]
        M = 1
        for s in shape[:-1]:
            M *= s
        x2 = x.reshape(M, N)
        out = torch.empty_like(x2)
        BLOCK_N = 1
        while BLOCK_N < N:
            BLOCK_N <<= 1
        _argsort_sin_kernel[(M,)](x2, out, N, N, BLOCK_N=BLOCK_N)
        return out.reshape(shape)
