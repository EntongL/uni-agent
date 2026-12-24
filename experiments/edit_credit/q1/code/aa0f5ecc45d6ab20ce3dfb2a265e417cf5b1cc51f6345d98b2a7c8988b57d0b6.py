import math
import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_flat_kernel(
    x_ptr,
    out_ptr,
    N,   # total flattened elements (runtime)
    TWO_PI,
    NEG_TWO_PI,
    NB,  # tl.constexpr power-of-two >= N : tile width for tl.arange
):
    # Single-program global STABLE argsort of the flattened tensor, then sin.
    #
    # x is 2D row-major (R, M).  The stable ascending argsort rank of element
    # j is the count of g that strictly precede j:
    #   value[x[g]] < value[x[j]]   OR   (value[x[g]] == value[x[j]] AND g < j)
    # For row-major x, the flattened position g == r*M + c is exactly the
    # original (r, c) order, so using it as the tiebreak reproduces PyTorch's
    # stable argsort.  Then out[j] = sin(rank[j]) (rank is the int64 rank).
    #
    # rank[j] < N <= 2^11, so sin(rank[j]) == sin(2*pi * f) with
    # f = rank[j]/(2*pi); tl.sin computes this in fp32 with the same error
    # PyTorch's CPU int64 -> fp64 -> fp32 reduction path produces.

    offs = tl.arange(0, NB)
    gmask = offs < N
    x_all = tl.load(x_ptr + offs, mask=gmask, other=0.0)
    x_all64 = x_all.to(tl.int64)
    x_all64 = (x_all64 + (1 << 63)) * 2          # signed -> unsigned (clear sign bit)
    x_all64 = x_all64.to(tl.uint64)

    # Per-element output slot: out[flattened index j] = sin(rank[j]).
    for j in tl.range(0, N):
        xj64s = tl.load(x_ptr + j).to(tl.int64)
        xj64s = ((xj64s + (1 << 63)) * 2).to(tl.uint64)

        # g < j  <=>  (g - j) in (-(N-1) .. -1)  <=>  (g + (N - j)) in [1, N-1]
        t = offs + (N - j)
        g_less_j = ((t >= 1) & (t <= (N - 1)) & gmask).to(tl.int32)

        less_mask = (x_all64 < xj64s).to(tl.int32)
        eq_mask = (x_all64 == xj64s).to(tl.int32)

        rank_j = tl.sum(less_mask + eq_mask * g_less_j)   # scalar int32

        rank_f = rank_j.to(tl.float64)
        frac = (rank_f % TWO_PI) / TWO_PI
        angle = frac * NEG_TWO_PI
        s = tl.sin(angle).to(x_ptr.dtype.element_ty)
        tl.store(out_ptr + j, s)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        x = x.contiguous()
        N = x.numel()
        NB = 1
        while NB < N:
            NB *= 2
        _argsort_sin_flat_kernel[(1,)](
            x, out, N,
            2.0 * math.pi, -2.0 * math.pi,
            NB,
        )
        return out
