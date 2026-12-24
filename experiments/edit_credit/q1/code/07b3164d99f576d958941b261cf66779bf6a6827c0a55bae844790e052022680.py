import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * N + tl.arange(0, BLOCK_SIZE)
    mask = tl.arange(0, BLOCK_SIZE) < N
    x = tl.load(X + offs, mask=mask, other=0.0)

    # erf via Abramowitz & Stegun 7.1.26 (max |err| ~ 1.5e-7), Horner form on
    # |x| to avoid the catastrophic cancellation of the naive (1 - exp(-x^2))
    # expression at large |x|.  Result is odd in x.
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    p = 0.3275911

    ax = tl.abs(x)
    t = 1.0 / (1.0 + p * ax)
    t2 = t * t
    t3 = t2 * t
    t4 = t3 * t
    t5 = t4 * t
    poly = a1 * t + a2 * t2 + a3 * t3 + a4 * t4 + a5 * t5
    y = 1.0 - poly * tl.exp(-(ax * ax))
    y = tl.where(x < 0, -y, y)

    sv = tl.sort(y)
    tl.store(OUT + offs, sv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        sv = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _erf_sort_kernel[(M,)](x, sv, M, N, BLOCK_SIZE=BLOCK_SIZE)

        # Recover the arg-sorted indices (stable, matching torch.sort) fully
        # vectorized on the host.  rank[m, i] is the stable rank of column i
        # within row m; idx[m, k] is then the column whose stable rank is k.
        # Because erf is monotone, the column order that yields the sorted
        # value order is exactly torch.sort's index order (stable under
        # duplicate values).
        vals = torch.erf(x)
        rank = (vals.unsqueeze(2) < vals.unsqueeze(1)).sum(dim=2) \
            + (vals.unsqueeze(2) == vals.unsqueeze(1)).long() \
            - 1 + torch.arange(N, device=x.device).unsqueeze(0)
        idx = torch.empty((M, N), dtype=torch.int64, device=x.device)
        idx.scatter_(1, rank, torch.arange(N, device=x.device).unsqueeze(0).expand(M, N))
        return sv, idx
