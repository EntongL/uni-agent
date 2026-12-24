import torch
import triton
import triton.language as tl


# Reference operator:
#   x = torch.floor(x)
#   x = torch.max(x)
#   return x
# Input: a single float tensor (e.g. (64, 128)). Output: 0-dim scalar tensor
# holding the maximum of the elementwise-floored input, in the input dtype.
#
# Implemented as a genuine two-stage parallel reduction:
#   Stage 1: a 2D grid of programs, each reducing one 2D tile of the floored
#            input to a per-tile scalar partial max.
#   Stage 2: one program reduces the (small) vector of partials to the final
#            scalar.


@triton.jit
def _tile_floor_max_kernel(
    X,                       # *f32, row-major (M, N)
    PARTIAL,                 # *f32, length M_BLOCKS * N_BLOCKS
    M, N,
    M_BLOCKS, N_BLOCKS,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mask = (rm[:, None] < M) & (rn[None, :] < N)

    offs = rm[:, None] * N + rn[None, :]
    x = tl.load(X + offs, mask=mask, other=float("-inf"))
    xf = tl.floor(x)
    xf = tl.where(mask, xf, float("-inf"))

    tile_max = tl.max(tl.max(xf, 1), 0)
    tl.store(PARTIAL + pid_m * N_BLOCKS + pid_n, tile_max)


@triton.jit
def _reduce_partials_kernel(
    PARTIAL,                 # *f32, length P (= M_BLOCKS * N_BLOCKS)
    OUT,                     # *f32, length 1
    P,
    BP: tl.constexpr,
):
    offs = tl.arange(0, BP)
    mask = offs < P
    v = tl.load(PARTIAL + offs, mask=mask, other=float("-inf"))
    v = tl.where(mask, v, float("-inf"))
    tl.store(OUT, tl.max(v, 0))


def _cdiv(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def _next_pow2(n: int) -> int:
    n = max(1, int(n))
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x2 = x.contiguous()
        if x2.dim() == 1:
            x2 = x2.reshape(1, -1)
        elif x2.dim() > 2:
            lead = 1
            for d in x2.shape[:-1]:
                lead *= int(d)
            x2 = x2.reshape(lead, int(x2.shape[-1]))
        M = int(x2.shape[0])
        N = int(x2.shape[1])

        out = torch.empty((), device=x.device, dtype=x.dtype)

        # 2D tile geometry. Cap tile so the program-count grid stays moderate.
        BM = min(_next_pow2(M), 32)
        BN = min(_next_pow2(N), 32)
        M_BLOCKS = _cdiv(M, BM)
        N_BLOCKS = _cdiv(N, BN)

        P = M_BLOCKS * N_BLOCKS
        partial = torch.empty((P,), device=x.device, dtype=x.dtype)

        _tile_floor_max_kernel[(M_BLOCKS, N_BLOCKS)](
            x2, partial, M, N, M_BLOCKS, N_BLOCKS, BM=BM, BN=BN
        )

        BP = _next_pow2(P)
        _reduce_partials_kernel[(1,)](partial, out, P, BP=BP)
        return out
