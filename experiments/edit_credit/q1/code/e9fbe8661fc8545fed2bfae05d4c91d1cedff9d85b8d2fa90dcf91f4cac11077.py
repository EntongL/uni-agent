import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(X, OUT, IDX, YB, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, BLOCK_SIZE)
    mask = r < N
    offs = pid * N + r
    x = tl.load(X + offs, mask=mask, other=0.0)

    # Same libdevice erf as torch.erf -> identical values to the reference.
    y = tl.erf(x)

    # Keep y in global memory so the argsort gather below reads through
    # tl.load (a *global* load), which this remote Triton supports.  A plain
    # local-tensor index (y[rank]) triggers an unsupported local-gather path.
    tl.store(YB + offs, y, mask=mask)

    # Stable ascending argsort of y.  rank[c] = #{k<c : y[k]<y[c]} +
    # #{k<c : y[k]==y[c]} = the 0-based position element c lands at after a
    # stable sort.  tl.gather(yb, rank) then collects the sorted values.
    less = (y[:, None] < y[None, :]) & (r[:, None] < r[None, :])
    eq = (y[:, None] == y[None, :]) & (r[:, None] < r[None, :])
    rank = (less.to(tl.int32) + eq.to(tl.int32)).sum(1)
    yb = tl.load(YB + offs)

    sv = tl.gather(yb, rank, 0)
    si = tl.gather(r.to(tl.int32), rank, 0)

    tl.store(OUT + offs, sv, mask=mask)
    tl.store(IDX + offs, si.to(tl.int64), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        idx = torch.empty((M, N), dtype=torch.int64, device=x.device)
        yb = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _erf_sort_kernel[(M,)](x, out, idx, yb, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out, idx
