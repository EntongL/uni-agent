import torch
import triton
import triton.language as tl


@triton.jit
def _rip_sort_kernel(
    X, O,
    D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr, R: tl.constexpr,
):
    pid = tl.program_id(0)

    # decompose pid into (b, m, n, i); i fastest (innermost), then n, m, b.
    i = pid % D1
    r1 = pid // D1
    n = r1 % D3
    r2 = r1 // D3
    m = r2 % D2
    b = r2 // D2

    # xflat is (D0*D1, D2*D3) contiguous; xflat[b*D1 + i, m*D3 + n] = x[b,i,m,n].
    # one program per (b,m,n,i): out[b,i,m,n,r] (r in 0..R-1) is the (i+1)-th order
    # statistic of the D1 values of that (m,n) column, stored in the repeated block
    # [out[b,i,m,n,0..R-1]] which sits flat at (b*D1R + i*R + r)*(D2*D3) + m*D3 + n.
    base = X + (b * D1 + m * D3 + n)
    vrank = tl.load(base + i * (D2 * D3))
    less = 0.0
    greater = 0.0
    for j in tl.static_range(D1):
        vj = tl.load(base + j * (D2 * D3))
        less = less + tl.where(vj < vrank, 1.0, 0.0)
        greater = greater + tl.where(vj > vrank, 1.0, 0.0)
    sel = (less <= i) & (i <= greater)

    # outflat is (D0*D1*R, D2*D3) contiguous; outflat[b*D1*R + i*R + r, m*D3 + n].
    obase = O + (b * (D1 * R) + i * R) * (D2 * D3) + m * D3 + n
    tl.store(obase, vrank, mask=sel)
    for r in tl.static_range(R):
        tl.store(obase + r * (D2 * D3), vrank, mask=sel)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        R = int(self.repeat_interleave_repeats)
        d = int(self.sort_dim)
        nd = x.dim()
        if nd == 4:
            D0, D1, D2, D3 = x.shape
        elif nd == 3:
            D0, D1, D2 = x.shape
            D3 = 1
        else:
            D0, D1 = x.shape
            D2 = 1
            D3 = 1
        xflat = x.contiguous().reshape(D0 * D1, D2 * D3)
        outflat = torch.empty(D0 * D1 * R, D2 * D3, dtype=x.dtype, device=x.device)
        grid = (D0 * D2 * D3 * D1,)
        _rip_sort_kernel[grid](xflat, outflat, D0, D1, D2, D3, R)
        oshape = list(x.shape)
        oshape[d] = D1 * R
        return outflat.reshape(oshape)
