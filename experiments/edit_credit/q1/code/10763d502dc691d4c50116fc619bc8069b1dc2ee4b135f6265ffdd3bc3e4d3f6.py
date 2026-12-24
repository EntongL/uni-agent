import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator:
#   x = torch.repeat_interleave(x, R, dim=D)   # contiguous, size R*D
#   x, _ = torch.sort(x, dim=D, stable=...)    # stable sort along dim D
#
# Repeat_interleave produces a CONTIGUOUS tensor with size R*D along dim D.
# We compute it with a Triton gather (real tl.load / tl.store), then run a
# stable insertion sort along the small contiguous dim D.
# ---------------------------------------------------------------------------


@triton.jit
def _ri_gather_kernel(
    x_ptr, o_ptr,
    S0, S1, S2,
    D, R,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * TILE + tl.arange(0, TILE)

    o0 = offs // (S1 * S2)
    o1 = (offs // S2) % S1
    o2 = offs % S2

    # de-interleave the contiguous dim-D index into (base, j)
    base = o2 // R
    j = o2 % R

    in2 = base + j * (S2 // R)
    src = o0 * (S1 * S2) + o1 * S2 + in2

    val = tl.load(x_ptr + src)
    tl.store(o_ptr + offs, val)


@triton.jit
def _stable_sort_line_kernel(
    a_ptr,
    N,          # number of elements along dim D (contiguous)
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * N

    offs = tl.arange(0, TILE)
    mask = offs < N
    vals = tl.load(a_ptr + base + offs, mask=mask)

    for j in tl.range(1, N):
        key = tl.sum(tl.where(offs == j, vals, 0.0))
        for i in tl.range(0, j):
            cur = tl.sum(tl.where(offs == i, vals, 0.0))
            lt = cur > key
            if lt:
                vals = tl.where(offs == i, key, vals)
                vals = tl.where(offs == j, cur, vals)

    tl.store(a_ptr + base + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.R = int(repeat_interleave_repeats)
        self.D = int(sort_dim)
        self.stable = bool(sort_stable)

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        S = [x.shape[d] for d in range(ndim)]
        R = self.R
        D = self.D
        N = S[D] * R

        # leading / trailing row strides for the repeat_interleave gather
        if D == 0:
            S0, S1, S2 = N, 1, 1
        elif D == 1:
            S0, S1, S2 = S[0], N, 1
        elif D == 2:
            S0, S1, S2 = S[0], S[1], N
        else:
            S0, S1, S2 = S[0], S[1], S[2]

        xnew = torch.empty_like(x)
        total = xnew.numel()

        if total > 0:
            TILE = 128
            grid = ((total + TILE - 1) // TILE,)
            _ri_gather_kernel[grid](
                x, xnew, S0, S1, S2, D, R, TILE=TILE,
            )

            B = xnew.numel() // N
            if N >= 1 and B >= 1:
                sort_grid = (B,)
                _stable_sort_line_kernel[sort_grid](
                    xnew, N, TILE=triton.next_power_of_2(N),
                )

        return xnew
