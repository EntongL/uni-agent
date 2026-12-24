import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_kernel(
    x_ptr, out_ptr,
    D0, D1, D2, D3,
    OD0, OD1, OD2, OD3,
    NS0, NS1, NS2, NS3,
    N: tl.constexpr, Nv: tl.constexpr, R: tl.constexpr,
):
    # repeat_interleave(x, R, dim) then stable sort along dim, per (0,2,3) slice.
    #   r[j] = x[j // R], j in [0, N), N = Nv * R.
    # Stable-sort insertion position (rank) of the element at repeat-index j:
    #   rank[j] = #{ m : x[m//R] < x[j//R] }  +  #{ n < jj[j] : x[n] == x[jj[j]] }
    # and out[rank[j]] = r[j].  rank is a permutation of [0,N) (each value unique),
    # so the gather below is unambiguous.  Only 2x2 index grids are used (no clone /
    # scalar-collapse), so there is no in-loop aliasing.
    pid = tl.program_id(0)
    o0 = pid // (NS1 * NS2 * NS3)
    tmp = pid % (NS1 * NS2 * NS3)
    o1 = tmp // (NS2 * NS3)
    tmp = tmp % (NS2 * NS3)
    o2 = tmp // NS3
    o3 = tmp % NS3

    xrow = x_ptr + o0 * D0 + o1 * D1 + o2 * D2 + o3 * D3
    orow = out_ptr + o0 * OD0 + o1 * OD1 + o2 * OD2 + o3 * OD3

    i = tl.arange(0, N)
    m = tl.arange(0, N)
    n = tl.arange(0, Nv)

    xn = tl.load(xrow + n * D1)                              # [Nv]
    jj = i // R                                              # [N] src of r[i]
    rj = tl.sum(tl.where(n[None, :] == jj[:, None],
                         xn[None, :], tl.zeros_like(xn)[None, :]), 1)  # [N] r[i]=x[jj[i]]

    # strict-less count over repeat indices m:  L[j] = #{ m : x[m//R] < x[j//R] }
    mm = m // R                                              # [N]
    xm = tl.sum(tl.where(n[None, :] == mm[:, None],
                         xn[None, :], tl.zeros_like(xn)[None, :]), 1)  # [N] x[m//R]
    LT = (xm[None, :] < rj[:, None]).to(tl.int32)            # [j][m]
    L = tl.sum(LT, 1)                                        # [j]

    # equal-and-earlier count over source indices n:  E[j] = #{ n < jj : x[n] == x[jj] }
    eqn = (xn[None, :] == rj[:, None])                       # [j][n]
    ltj = (n[None, :] < jj[:, None])                         # [j][n]
    E = tl.sum((eqn & ltj).to(tl.int32), 1)                  # [j]

    rank = L + E                                             # [j] insertion position
    pos = tl.arange(0, N)                                    # [p]
    match = (rank[:, None] == pos[None, :])                  # [j][p] exactly one 1 per j
    val = tl.sum(tl.where(match, rj[:, None], tl.zeros_like(rj)[:, None]), 0)  # [p]
    tl.store(orow + pos * OD1, val)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super(ModelNew, self).__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        shape = list(x.shape)
        self_dim = self.sort_dim
        r = self.repeat_interleave_repeats
        n = shape[self_dim]
        nd = len(shape)

        D = [1] * nd
        for d in range(nd - 1, -1, -1):
            D[d] = D[d + 1] * shape[d + 1] if d + 1 < nd else 1

        newshape = list(shape)
        newshape[self_dim] = n * r
        OD = [1] * nd
        for d in range(nd - 1, -1, -1):
            OD[d] = OD[d + 1] * newshape[d + 1] if d + 1 < nd else 1
        NS = [1] * nd
        for d in range(nd - 1, -1, -1):
            NS[d] = NS[d + 1] * newshape[d + 1] if d + 1 < nd else 1

        x = x.contiguous()
        out = torch.empty(newshape, dtype=x.dtype, device=x.device)

        total = NS[0] * NS[1] * NS[2] * NS[3]
        _ri_sort_kernel[(total,)](
            x, out,
            D[0], D[1], D[2], D[3],
            OD[0], OD[1], OD[2], OD[3],
            NS[0], NS[1], NS[2], NS[3],
            N=n * r, Nv=n, R=r,
        )
        return out
