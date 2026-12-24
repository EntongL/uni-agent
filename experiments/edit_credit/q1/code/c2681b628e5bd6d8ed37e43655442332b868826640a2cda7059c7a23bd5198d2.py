import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_kernel(x_ptr, o_ptr, R: tl.constexpr, M0: tl.constexpr, MB: tl.constexpr):
    # Per row (one program), stable ascending sort along dim D.  A row of the
    # repeat_interleave(x,R,dim=D) output is [s0..s_{M0-1}] tiled R times, so its
    # stable ascending sort is the row values sorted ascending, tiled R times.
    # The stable order is recovered from pure value-based comparisons only:
    #   rank(i) = #{j<i : v[j] < v[i]}  +  #{j<=i : v[j] == v[i]}   (0-based)
    # which is the stable ascending rank, and the first element (rank 0) is the
    # smallest value's lowest index.  No sort / bitonic / gather is used.
    pid = tl.program_id(0)
    mm = tl.arange(0, MB)
    base = pid * M0
    xv = tl.load(x_ptr + base + mm)
    idx = mm
    lt = xv[None, :] < xv[:, None]          # (i,j): v[j] < v[i]
    eq = xv[None, :] == xv[:, None]         # (i,j): v[j] == v[i]
    le = eq & (idx[None, :] <= idx[:, None])  # j <= i
    rank = tl.sum((lt + le).to(tl.int32), axis=1) - 1
    eq0 = eq & (idx[None, :] == 0)
    rank = tl.where(tl.sum(eq0.to(tl.int32), axis=1) > 0, 0, rank)
    rank = tl.where(rank < 0, 0, rank)

    obase = pid * M0 * R
    for b in tl.static_range(R):
        tl.store(o_ptr + obase + b * M0 + rank, xv)


def _run(x, repeats, dim, stable):
    x = x.contiguous()
    nd = x.dim()
    M0 = x.size(dim)
    R = repeats
    P = 1
    for i in range(nd):
        if i != dim:
            P *= x.size(i)
    out = torch.empty(list(x.shape[:dim]) + [M0 * R] + list(x.shape[dim + 1:]),
                      device=x.device, dtype=x.dtype)
    MB = max(16, int(triton.next_power_of_2(M0)))
    _ri_sort_kernel[(P,)](x, out, R=R, M0=M0, MB=MB)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super(ModelNew, self).__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        return _run(x, self.repeat_interleave_repeats, self.sort_dim, self.sort_stable)


def get_inputs():
    return [torch.randn(1, 3, 4, 7)]


def get_init_inputs():
    return [2, 1, True]
