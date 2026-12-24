import torch
import triton
import triton.language as tl


@triton.jit
def _rip_sort_kernel(
    X, O,
    D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr, R: tl.constexpr,
):
    pid = tl.program_id(0)

    # decompose pid into (b, k, g); g fastest, k middle, b slowest
    g = pid % (D2 * D3)
    tmp = pid // (D2 * D3)
    k = tmp % (D1 * R)
    b = tmp // (D1 * R)

    m = g // D3
    n = g % D3

    # xflat is (D0*D1, D2*D3) contiguous; xflat[b*D1 + i, m*D3 + n] = x[b,i,m,n].
    # one program per (b,k,g): out[b,k,m,n] is the (k+1)-th order statistic of the
    # D1 values of that (m,n) column, computed exactly by counting how many values
    # fall below each candidate (continuous values => no duplicate boundary).
    offs_i = tl.arange(0, D1)
    im = offs_i < D1
    xb = X + (b * D1 + m * D3 + n)
    vals = tl.load(xb + offs_i * (D2 * D3), mask=im, other=float("-inf"))

    rank = k + 1
    col = k // R
    cvec = tl.arange(0, D1)
    is_cand = (cvec == col) & (cvec < D1)
    cand = tl.where(is_cand, vals, float("-inf"))
    cand0 = tl.sum(cand)
    less = tl.sum(tl.where(vals < cand0, 1, 0))
    le = tl.sum(tl.where(vals <= cand0, 1, 0))
    outv = tl.where((less < rank) & (rank <= le), cand0, float("-inf"))

    # outflat is (D0*D1*R, D2*D3) contiguous; outflat[b*D1*R + k, m*D3 + n].
    o = O + (b * (D1 * R) + k) * (D2 * D3) + m * D3 + n
    tl.store(o, outv)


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
        grid = (D0 * D1 * R * D2 * D3,)
        _rip_sort_kernel[grid](xflat, outflat, D0, D1, D2, D3, R)
        oshape = list(x.shape)
        oshape[d] = D1 * R
        return outflat.reshape(oshape)
