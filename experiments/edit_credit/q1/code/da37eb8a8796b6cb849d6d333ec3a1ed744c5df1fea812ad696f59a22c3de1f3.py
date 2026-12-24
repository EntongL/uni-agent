import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(X, OUT, IDX, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * N + tl.arange(0, BLOCK_SIZE)
    mask = tl.arange(0, BLOCK_SIZE) < N
    x = tl.load(X + offs, mask=mask, other=0.0)

    # erf via Abramowitz & Stegun 7.1.26 (max |err| ~ 1.5e-7), computed with
    # Horner form on |x| to avoid the catastrophic cancellation of the naive
    # (1 - exp(-x^2)) expression at large |x|.  Result is odd in x.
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
    si = tl.argsort(y)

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
