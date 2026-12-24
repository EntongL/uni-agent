import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k_nansum_sorted_rows(Sp, op,
                          S0, S1, S2, S3,
                          M0, M1, M2, M3,
                          nP, nQ, nR,
                          N0, N1, N2, N3,
                          n0v, n1v, n2v, n3v,
                          K: tl.constexpr):
    pid = tl.program_id(0)
    r3 = pid % N3
    r2 = r3 // N3
    i2 = r2 % N2
    r1 = r2 // N2
    i1 = r1 % N1
    i0 = r1 // N1
    baseS = i0 * S0 + i1 * S1 + i2 * S2 + i3 * S3
    p0 = i0 * n0v
    p1 = i1 * n1v
    p2 = i2 * n2v
    p3 = i3 * n3v

    po = tl.arange(0, K)
    pk = p0 + po
    p3r = p3 + tl.arange(0, K)[None, :]
    mrow = pk < N0
    mcol = p3r < N3
    off = pk[:, None] * S0 + p1 * S1 + p2 * S2 + p3r
    vals = tl.load(Sp + off, mask=mrow[:, None] & mcol[None, :], other=0.0)
    fin = tl.isfinite(vals)
    s = tl.sum(tl.where(fin, vals, 0.0))
    tl.store(op + pid, s)


class ModelNew(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        a = args[0] if args else kwargs.get("axis", 3)
        if isinstance(a, (list, tuple)):
            a = a[0]
        if isinstance(a, torch.Tensor):
            a = a.reshape(-1)[0].item()
        self.axis = int(a) if a is not None else 3

    def forward(self, x):
        x = x.contiguous()
        nd = x.dim()
        sh = list(x.shape)
        ax = self.axis % nd if nd else 0
        axi = ax if ax >= 0 else nd + ax
        S = x.stride()
        axv = list(range(nd))
        perm = [axi] + [d for d in axv if d != axi]
        inv = [0] * nd
        for j, d in enumerate(perm):
            inv[d] = j
        P = x.permute(perm).contiguous()
        dS = P.stride()
        dsh = list(P.shape)
        S0 = dS[inv[0]]
        S1 = dS[inv[1]]
        S2 = dS[inv[2]]
        S3 = dS[inv[3]]
        n0 = dsh[inv[0]]
        n1 = dsh[inv[1]]
        n2 = dsh[inv[2]]
        n3 = dsh[inv[3]]
        K = triton.next_power_of_2(max(n0, n3, 1))
        K = max(2, K)
        P2, _ = torch.sort(P, dim=0)
        out = torch.empty((n0, n1, n2, n3), dtype=P2.dtype, device=P2.device)
        grid = (n0 * n1 * n2 * n3,)
        _k_nansum_sorted_rows[grid](
            P2, out,
            S0, S1, S2, S3,
            n0, n1, n2, n3,
            n0, n1, n2, n3,
            n0, n1, n2, n3,
            n0v=n0, n1v=n1, n2v=n2, n3v=n3,
            K=K, num_warps=8)
        osh = list(sh)
        del osh[axi]
        return out.reshape(osh)
