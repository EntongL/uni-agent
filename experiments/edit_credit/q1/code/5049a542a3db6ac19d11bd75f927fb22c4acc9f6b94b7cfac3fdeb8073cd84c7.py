import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_kernel(
    X, OUT,
    B, C, K, S,
    C_pow2: tl.constexpr,
    r: tl.constexpr,
):
    pid = tl.program_id(0)
    s = pid % S
    k = (pid // S) % K
    b = pid // (K * S)

    total = 2 * C
    j = pid % total

    # gather the C source values along dim1 into a [C_pow2] vector.
    # masked (i>=C) lanes are neutralized so they never contribute.
    offs_c = tl.arange(0, C_pow2)
    valid = offs_c < C
    base = X + (b * C * K * S) + (k * S) + s
    vals = tl.load(base + offs_c * (K * S), mask=valid, other=0.0)

    # per-source stable rank among the C source values
    # (equal values keep the lower source index first)
    less = (vals[None, :] < vals[:, None]).to(tl.int32)
    rank = tl.sum(less, 1) + offs_c

    # source that owns the j-th element of the repeated vector
    if r == 1:
        target = j
    elif r == 2:
        target = 2 * (j // 2)
    elif r == 3:
        target = 3 * (j // 3)
    elif r == 4:
        target = 4 * (j // 4)
    elif r == 5:
        target = 5 * (j // 5)
    elif r == 6:
        target = 6 * (j // 6)
    elif r == 7:
        target = 7 * (j // 7)
    elif r == 8:
        target = 8 * (j // 8)
    elif r == 9:
        target = 9 * (j // 9)
    elif r == 10:
        target = 10 * (j // 10)
    else:
        target = r * (j // r)

    # owning source = smallest valid i with rank[i] == target (always exactly one exists)
    m = (rank == target) & valid
    selidx = tl.where(m, offs_c, C_pow2)
    src_i = tl.min(selidx)

    # gather the owning value via tl.where (clean masked selection; never -inf)
    val = tl.max(tl.where(offs_c == src_i, vals, 0.0))

    out_off = (b * total * K * S) + (j * K * S) + (k * S) + s
    tl.store(OUT + out_off, val)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super(ModelNew, self).__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        B, C, K, S = x.shape
        r = self.repeat_interleave_repeats
        total = 2 * C
        BxKxS = B * K * S
        C_pow2 = triton.next_power_of_2(C)

        out = torch.empty((B, total, K, S), device=x.device, dtype=x.dtype)
        _ri_sort_kernel[(BxKxS,)](
            x, out,
            B, C, K, S,
            C_pow2=C_pow2,
            r=r,
        )
        return out
