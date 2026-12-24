import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr, CHUNK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('inf'))

    # rank[i] = number of elements strictly smaller than x[i], plus the number
    # of earlier-index equal elements (stable tie-break).  Computed with
    # chunked pairwise comparisons to keep the intermediate matrix small.
    less = tl.zeros((BLOCK_SIZE,), dtype=x.dtype)
    eq_earlier = tl.zeros((BLOCK_SIZE,), dtype=x.dtype)
    for c in range(0, BLOCK_SIZE, CHUNK):
        co = c + tl.arange(0, CHUNK)
        cmask = co < N
        xc = tl.load(base + co, mask=cmask, other=float('inf'))
        # [i, j] matrix: row i is x[i], col j is x[c+j]
        cmp_less = (x[:, None] > xc[None, :]).to(x.dtype)
        cmp_eq = (x[:, None] == xc[None, :]).to(x.dtype)
        tie = (co[None, :] <= offs[:, None]).to(x.dtype)
        less += tl.sum(cmp_less, 1)
        eq_earlier += tl.sum(cmp_eq * tie, 1)
    rank = less + eq_earlier  # 0-based stable rank

    half = N // 2
    lo_mask = (rank == (half - 1)) & mask
    hi_mask = (rank == half) & mask
    lo = tl.sum(tl.where(lo_mask, x, 0.0), 0)
    hi = tl.sum(tl.where(hi_mask, x, 0.0), 0)
    med = (lo + hi) * 0.5
    e = tl.exp(2.0 * med)
    res = (e - 1.0) / (e + 1.0)
    tl.store(Y + row, res)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        batch, N = x.shape
        y = torch.empty((batch,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        CHUNK = 32
        _median_tanh_kernel[(batch,)](x, y, N, BLOCK_SIZE=BLOCK_SIZE, CHUNK=CHUNK)
        return y
