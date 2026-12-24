import torch
import triton
import triton.language as tl


# Bitonic sort of each length-N slice along the chosen (last, contiguous) dim.
# The reference computes gather(x, dim, argsort(x, dim)) == the per-slice sorted
# values (ascending). Ties do not affect the gathered *values*, only their order,
# and the multiset of sorted values is unique, so a plain value sort matches.
#
# Vectorized in-register-free bitonic network: lane axis c in [0, N). Each pass
# with stride s (power of two) exchanges lane c with partner c^s. Partner is
# obtained by a permuted load from a scratch buffer (unit stride along the slice).
# c^s flips bit log2(s): partner = c - s if bit set else c + s.


@triton.jit
def _bitonic_sort_slice_kernel(
    x_ptr,          # *fP  source, row-major 2D (R, N), dim=1 last contiguous
    scratch_ptr,    # *fP  (R, N) contiguous scratch
    out_ptr,        # *fP  (R, N) output
    R,              # int  number of rows (programs)
    N: tl.constexpr,
    LOGN: tl.constexpr,
):
    r = tl.program_id(0)

    c = tl.arange(0, N)  # lane index within the slice

    # Load the row from x (contiguous along last dim).
    xrow = x_ptr + r * N + c
    vals = tl.load(xrow)

    # Seed scratch with the row.
    sb = r * N
    tl.store(scratch_ptr + sb + c, vals)

    # Bitonic sort ascending on scratch[sb + c].
    # size = 2, 4, ..., N ; stride = size/2, size/4, ..., 1
    for k in tl.static_range(1, LOGN + 1):
        # size = 2**k
        for j in tl.static_range(k - 1, -1, -1):
            # s = 2**j  (compile-time constant via static_range over exponent)
            s = 1 << j
            size = 1 << k

            cc = c  # lane
            # partner = cc ^ s  ==  cc - s if (cc // s) % 2 == 1 else cc + s
            bitset = ((cc // s) % 2) == 1
            partner = tl.where(bitset, cc - s, cc + s)

            a = tl.load(scratch_ptr + sb + cc)
            b = tl.load(scratch_ptr + sb + partner)

            mn = tl.minimum(a, b)
            mx = tl.maximum(a, b)

            # direction: ascending if (cc // size) % 2 == 0 else descending
            asc = ((cc // size) % 2) == 0

            # lane cc is the "low" index of the pair iff cc < partner
            cc_is_low = cc < partner

            # For ascending: low slot gets min, high slot gets max.
            # For descending: low slot gets max, high slot gets min.
            # Value destined for low slot:
            low_val = tl.where(asc, mn, mx)
            # Value destined for high slot:
            high_val = tl.where(asc, mx, mn)

            newv = tl.where(cc_is_low, low_val, high_val)

            tl.store(scratch_ptr + sb + cc, newv)

    # Read sorted result from scratch and store to out.
    sortedv = tl.load(scratch_ptr + sb + c)
    tl.store(out_ptr + r * N + c, sortedv)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, weight_shape):
        super(ModelNew, self).__init__()
        # Mirror reference parameter so state_dict / param shapes line up, though
        # the operator output does not depend on it.
        self.weight = torch.nn.Parameter(torch.randn(*weight_shape))
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        # Reference: 2D (R, N), dim=1 (last), contiguous. N power of two.
        R = x.shape[0]
        N = x.shape[1]

        logn = N.bit_length() - 1
        assert (1 << logn) == N, "N must be a power of two for this kernel"

        scratch = torch.empty_like(x)
        out = torch.empty_like(x)

        _bitonic_sort_slice_kernel[(R,)](
            x, scratch, out, R, N=N, LOGN=logn
        )
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1, (64, 128)]
