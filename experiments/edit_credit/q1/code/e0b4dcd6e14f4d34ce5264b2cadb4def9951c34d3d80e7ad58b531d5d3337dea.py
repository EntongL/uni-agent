import torch
import triton
import triton.language as tl


def _np2(v):
    n = 1
    while n < v:
        n *= 2
    return n


@triton.jit
def _ri_sort_kernel(
    x_can_ptr, o_can_ptr,
    SC, OC,          # canonical row stride (elements): source / output
    R: tl.constexpr,       # repeat_interleave factor
    Rp: tl.constexpr,      # next_pow2(R)
    Kp: tl.constexpr,      # K * R (output row length)
):
    pid = tl.program_id(0)

    rp = tl.arange(0, Rp)
    mR = rp < R
    # row base in canonical layout (sort dim moved to dim0)
    rowx = x_can_ptr + pid * SC
    rowo = o_can_ptr + pid * SC

    # gather the R sorted source elements into registers
    # element i (0..R-1) sits at rowx + (i * OC) ; rowx is row base (stride-1 row)
    vals = tl.load(rowx + rp * OC, mask=mR, other=float('-inf'))

    # stable rank of each element i within its R-neighborhood:
    #   rank_i = #{s<i: v_s < v_i} + #{s<i: v_s == v_i}
    # exact float equality, no epsilon. All comparisons in-register.
    rank = tl.zeros([Rp], dtype=tl.int32)
    for i in tl.static_range(0, Rp):
        vi = tl.sum(tl.where(rp == i, vals, 0.0))
        lt = tl.where(mR, (vals < vi), False)
        eq = tl.where(mR, ((vals == vi) & (rp < i)), False)
        lt_i = tl.sum(tl.where(rp == i, lt, False))
        eq_i = tl.sum(tl.where(rp == i, eq, False))
        rank += tl.where(rp == i, (lt_i + eq_i), 0)

    # output slot for element i = 2*i + rank_i ; its two copies (repeat) ->
    # slots 2*i + rank_i and 2*i + rank_i + 1
    slot = 2 * rp + rank
    # scatter both copies (each lands on a unique output slot -> permutation)
    tl.store(rowo + slot * OC, vals, mask=mR)
    tl.store(rowo + (slot + 1) * OC, vals, mask=mR)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = int(repeat_interleave_repeats)
        self.sort_dim = int(sort_dim)
        self.sort_stable = bool(sort_stable)

    def forward(self, x):
        x = x.contiguous()
        R = self.repeat_interleave_repeats
        d = self.sort_dim
        shape = list(x.shape)
        ndim = len(shape)
        K = shape[d]
        Kp = K * R
        dev = x.device

        # canonical form: sort dim -> dim0, then contiguous
        perm = [d] + [i for i in range(ndim) if i != d]
        x_can = x.permute(perm).contiguous()
        sc = int(x_can.stride(0))

        o_can = torch.empty((Kp,) + tuple(shape[i] for i in perm[1:]),
                            device=dev, dtype=x.dtype)
        oc = int(o_can.stride(0))

        Rp = _np2(R)
        N = o_can.numel() // Kp            # number of canonical rows

        _ri_sort_kernel[(N,)](
            x_can, o_can, sc, oc,
            R=R, Rp=Rp, Kp=Kp,
        )

        # undo canonical permutation back to original shape
        inv = [0] * ndim
        for i, p in enumerate(perm):
            inv[p] = i
        out = o_can.permute(inv).contiguous()
        return out
