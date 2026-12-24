import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(x_ptr, out_ptr, idx_ptr, N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    vals = tl.load(x_ptr + row * N + cols)
    vals = tl.math.erf(vals)
    # rank of each element: count elements j that sort before i
    # j sorts before i if vals[j] < vals[i], or (vals[j]==vals[i] and j < i)
    # Build NxN comparison: a[i,j] = 1 if j precedes i
    vi = vals[:, None]  # N x 1
    vj = vals[None, :]  # 1 x N
    ii = cols[:, None]  # N x 1
    jj = cols[None, :]  # 1 x N
    precedes = (vj < vi) | ((vj == vi) & (jj < ii))
    rank = tl.sum(precedes.to(tl.int32), axis=1)  # N
    # scatter: out[rank[i]] = vals[i], idx[rank[i]] = i
    # use where over cols == rank
    for i in tl.range(0, N):
        r = tl.sum(tl.where(cols == i, rank, 0))
        v = tl.sum(tl.where(cols == i, vals, 0))
        tl.store(out_ptr + row * N + r, v)
        tl.store(idx_ptr + row * N + r, i)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        idx = torch.empty(x.shape, dtype=torch.int32, device=x.device)
        N = x.shape[1]
        grid = (x.shape[0],)
        _erf_sort_kernel[grid](x, out, idx, N)
        return out, idx
