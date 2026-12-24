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
    j = tl.arange(0, N)
    n = tl.arange(0, Nv)

    xn = tl.load(xrow + n * D1)  # [Nv]
    jj = j // R  # [N] source index of repeated element j (r[j]=x[j//R])
    rj = tl.sum(tl.where(n[None, :] == jj[:, None], xn[None, :], tl.zeros_like(xn)[None, :]), 1)  # [N] = x[j//R]
    vi = tl.sum(tl.where(i[:, None] == i[None, :], rj[None, :], tl.zeros_like(rj)[None, :]), 1)  # [N]
    oi = i // R  # [N]

    lt = tl.where(rj[None, :] < vi[:, None], 1, 0)
    eqo = tl.where((rj[None, :] == vi[:, None]) & (jj[None, :] < oi[:, None]), 1, 0)
    rank = tl.sum(lt, 1) + tl.sum(eqo, 1)  # [N]

    # out[i] = rj[rank[i]] = x[(rank[i]//R)]  with tie-break rank[i]//R == i//R
    val = tl.sum(tl.where((rank[:, None] // R) == oi[None, :], rj[None, :], tl.zeros_like(rj)[None, :]), 1)  # [N]
    tl.store(orow + i * D1, val)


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
