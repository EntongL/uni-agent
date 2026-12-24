import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_repeat_kernel(
    x_ptr, out_ptr,
    N, R,
    BLOCK: tl.constexpr,
):
    # One program per output column j. N == BLOCK, a power of two.
    j = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    col = tl.load(x_ptr + rows * N + j)

    # Bitonic sort ascending. Compare-exchange over pairs (i, i^stride).
    # To avoid double-write conflicts, only the element with the smaller
    # index in each pair is responsible for updating both values.
    k = 2
    while k <= BLOCK:
        stride = k // 2
        while stride >= 1:
            partner = rows ^ stride
            # value at partner index: gather via one-hot (BLOCK x BLOCK)
            onehot = (rows[None, :] == partner[:, None])
            b = tl.sum(tl.where(onehot, col[None, :], 0.0), axis=1)
            a = col
            asc = ((rows // k) % 2) == 0
            mn = tl.minimum(a, b)
            mx = tl.maximum(a, b)
            # lower-indexed element of the pair takes min (asc) / max (desc)
            i_is_lower = rows < partner
            # value this element should hold after the exchange:
            my_val = tl.where(asc, mn, mx)
            # value the partner should hold:
            partner_val = tl.where(asc, mx, mn)
            # Only lower element writes both. Represent as: for element i,
            # if i is lower, col[i] = my_val. The partner's slot is updated
            # when we process the partner row (which is the higher index and
            # will read the already-updated value? No - simultaneous).
            # Instead: col[i] = my_val for lower, and for the higher element
            # we set it to partner_val of its (lower) partner.
            # For a higher element h, its partner p = h^stride < h, and the
            # value h should get is the "other" of p's exchange = partner_val(p).
            # partner_val(p) = where(asc(p), mx(p), mn(p)).
            # Compute for current row whether it is the higher side:
            # If rows > partner: this row is higher; it should take the value
            # that its lower partner assigns to the upper slot.
            # lower partner's my_val goes to lower slot; upper slot gets
            #   asc ? mx : mn  (same formula using a,b of the lower element).
            # For the higher element h, a_h = col[h], b_h = col[p].
            # The upper slot value = asc(p) ? max(a_p,b_p) : min(a_p,b_p)
            # where a_p = col[p] = b_h, b_p = col[h] = a_h.
            # So upper value = asc ? max(b_h, a_h) : min(b_h, a_h)
            #                = asc ? mx_h : mn_h   (same mn/mx, commutative)
            # Great: upper slot = where(asc, mx, mn), lower slot = where(asc, mn, mx).
            col = tl.where(i_is_lower, tl.where(asc, mn, mx),
                           tl.where(asc, mx, mn))
            stride = stride // 2
        k = k * 2

    # Write output: out[i*R + r, j] = col[i] for i in [0,N), r in [0,R)
    # Build full output column vector of length N*R via repeat_interleave.
    # out_row for index t in [0, N*R): source i = t // R
    t = tl.arange(0, BLOCK * R)
    src = t // R
    # gather col[src]
    onehot2 = (t[None, :] // R == rows[:, None])
    outcol = tl.sum(tl.where(onehot2, col[None, :], 0.0), axis=1)
    tl.store(out_ptr + t * N + j, outcol)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        M = x.shape[1]
        R = self.repeat_interleave_dimensions
        out = torch.empty((N * R, M), dtype=x.dtype, device=x.device)
        grid = (M,)
        _sort_and_repeat_kernel[grid](
            x, out, N, R, BLOCK=N,
            num_warps=4,
        )
        return out
