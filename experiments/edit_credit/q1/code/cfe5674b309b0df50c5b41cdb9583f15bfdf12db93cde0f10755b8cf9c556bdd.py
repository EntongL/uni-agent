import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference Model):
#     x = torch.repeat_interleave(x, R, dim=D)   # S[D] -> S[D]*R along dim D
#     x, _ = torch.sort(x, dim=D, stable=stable)
#
# Reduction of the two ops per "line" (fix every index except dim D):
#   * repeat_interleave turns the Sd source values [v_0..v_{Sd-1}] into the
#     sequence [v_0]*R, [v_1]*R, ... , [v_{Sd-1}]*R  (length N = Sd*R).
#   * a stable sort of that sequence equals repeat_interleave of the stably
#     sorted Sd values:  out[pos] = sorted_vals[pos // R]  for pos in 0..N-1.
#
# One Triton program handles one line (grid = B = M*P, M = prod dims < D,
# P = prod dims > D).  It gathers the Sd source scalars (stride P in flat
# memory), computes each value's stable rank rk_i = #{j: x_j<x_i} +
# #{j: j<i and x_j==x_i} (a permutation of 0..Sd-1 over the real sources),
# and writes out[pos] = the source value whose rk equals pos//R.
#
# Padding note: TILE/NTILE are powers of two >= Sd/N.  Padded source slots
# (i >= Sd, loaded as 0.0) MUST be excluded from every rank count and from
# the output selection, otherwise they inflate the ranks and win slots with
# the value 0.0.  Hence the valid_i / valid_j masks below.
# ---------------------------------------------------------------------------


@triton.jit
def _ri_sort_line_kernel(
    x_ptr,
    out_ptr,
    Sd, P, R,
    N,
    TILE: tl.constexpr,
    NTILE: tl.constexpr,
):
    pid = tl.program_id(0)
    m = pid // P
    p = pid % P

    i = tl.arange(0, TILE)
    im = i < Sd  # valid source slot (real, not padding)

    # gather the Sd source scalars of this line: flat = m*(Sd*P) + i*P + p
    base_src = m * (Sd * P) + p
    s = tl.load(x_ptr + base_src + i * P, mask=im, other=0.0)

    # valid-source masks: real sources only, on row (i) and column (j) axes
    valid_i = im[:, None]   # (TILE, 1)
    valid_j = im[None, :]   # (1, TILE)

    # stable rank rk_i = #{j: x_j < x_i} + #{j: j < i and x_j == x_i}
    # reduce over j restricted to valid sources.
    xi = s[:, None]
    xj = s[None, :]
    less = tl.sum(tl.where((xi - xj) > 0.0, 1, 0) * valid_j, 1)
    tie = tl.sum(
        tl.where(((xi - xj) == 0.0) & ((i[None, :] - i[:, None]) < 0), 1, 0)
        * valid_j,
        1,
    )
    rk = less + tie  # permutation of 0..Sd-1 over real i

    # out[pos] = value whose stable rank == pos // R,  pos in 0..N-1
    # reduce over i restricted to real sources.
    pos = tl.arange(0, NTILE)
    pm = pos < N
    q = pos // R
    out = tl.sum(tl.where(rk[:, None] == q[None, :], s[:, None], 0.0) * valid_i, 0)

    base_out = m * (N * P) + p
    tl.store(out_ptr + base_out + pos * P, out, mask=pm)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.R = int(repeat_interleave_repeats)
        self.D = int(sort_dim)
        self.stable = bool(sort_stable)

    def forward(self, x):
        x = x.contiguous()
        S = list(x.shape)
        nd = len(S)
        R = self.R
        D = self.D
        Sd = S[D]
        N = Sd * R

        # trailing extent P = prod of dims after D == contiguous stride(D);
        # leading count M = prod of dims before D = (numel//Sd) // P;
        # number of lines B = M*P = numel//Sd.  Scalar ops only (no loops /
        # no max / no min), derived from shape and stride.
        P = int(x.stride(D))
        B = int(x.numel() // Sd)
        M = B // P

        out_shape = list(S)
        out_shape[D] = N
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        grid = (B,)
        _ri_sort_line_kernel[grid](
            x, out, Sd, P, R, N,
            TILE=triton.next_power_of_2(Sd),
            NTILE=triton.next_power_of_2(N),
        )
        return out
