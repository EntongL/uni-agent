import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(X, OUT, IDX, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, BLOCK_SIZE)
    offs = pid * N + r
    mask = r < N
    x = tl.load(X + offs, mask=mask, other=0.0)

    # Same libdevice erf as torch.erf -> identical values to the reference.
    y = tl.erf(x)

    # Stable ascending argsort of y via a rank table + gather (no tl.argsort
    # in this Triton).  rank[c] = #{k<c : y[k]<y[c]} + #{k<c : y[k]==y[c]},
    # i.e. the 0-based position each element lands at after a stable sort.
    less = (y[:, None] < y[None, :]) & (r[:, None] < r[None, :])
    eq = (y[:, None] == y[None, :]) & (r[:, None] < r[None, :])
    rank = (less.to(tl.int32) + eq.to(tl.int32)).sum(1)

    sv = tl.gather(y, rank, 0)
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
        BLOCK_SIZE = triton.next_power_of_2(N)
        _erf_sort_kernel[(M,)](x, out, idx, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out, idx
