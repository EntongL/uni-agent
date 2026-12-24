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
    offs_i = tl.arange(0, D1)
    xb = X + (b * D1 + m * D3 + n)
    vals = tl.load(xb + offs_i * (D2 * D3), mask=offs_i < D1, other=float("-inf"))
    vals = tl.where(offs_i < D1, vals, float("-inf"))
    vals2d = tl.reshape(vals, (1, D1))

    # build v[k] = [x0,x0,...,x1,x1,...,x_{D1-1},...] (each value repeated R
    # times) then ascending-sort it; out[b,k,m,n] is the (k+1)-th order statistic.
    # each value is constant across its R sub-block, so sort the D1 block on
    # axis 1 and read column k // R (the R sub-position k % R is irrelevant).
    j = tl.arange(0, R)
    blk = tl.reshape(vals2d, (1, D1, 1))
    blk = tl.broadcast_to(blk, (1, D1, R))
    v = tl.reshape(blk, (1, D1 * R))
    vs = tl.sort(v, axis=1)
    vs1 = tl.reshape(vs, (D1 * R,))
    col = k // R
    cvec = tl.arange(0, D1 * R)
    outv = tl.sum(tl.where(cvec == col, vs1, float("-inf")))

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
