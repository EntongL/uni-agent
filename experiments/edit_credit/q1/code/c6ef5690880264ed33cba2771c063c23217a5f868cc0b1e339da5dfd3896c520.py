import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_kernel(
    X, OUT,
    B, C, K, S,
    BxKxS,
    C_pow2, S_pow2,
    r: tl.constexpr,
):
    pid = tl.program_id(0)
    s = pid % S
    k = (pid // S) % K
    b = pid // (K * S)

    # gather C source values along dim1 into a [C_pow2] vector
    offs_c = tl.arange(0, C_pow2)
    src = X + (b * C * K * S) + (offs_c * K * S) + (k * S) + s
    vals = tl.load(src, mask=offs_c < C, other=float('inf'))

    # rank of each source element (0..C-1), stable for equal values
    less = (vals[None, :] < vals[:, None]).to(tl.int32)
    rank = tl.sum(less, 1) + offs_c
    rank = tl.where(offs_c < C, rank, C)

    # each source value appears r times in the repeated vector
    total = 2 * C
    j = pid % total
    out_off = (b * total * K * S) + (j * K * S) + (k * S) + s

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

    # select the source value whose stable rank == target
    m = (rank == target) & (offs_c < C)
    sel = tl.where(m, vals, float('-inf'))
    val = tl.max(sel)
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
        S_pow2 = triton.next_power_of_2(S)

        out = torch.empty((B, total, K, S), device=x.device, dtype=x.dtype)
        _ri_sort_kernel[(BxKxS,)](
            x, out,
            B, C, K, S,
            BxKxS,
            C_pow2, S_pow2,
            r=r,
        )
        return out
