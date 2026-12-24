import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(X, Out, N, BLOCK: tl.constexpr):
    # Load the whole (small) vector, compute digamma elementwise, then cumsum.
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    # digamma via Lanczos approximation (double precision)
    z = tl.abs(x)
    # reflection to keep z in [0.5, inf)
    sign = tl.where(x < 0, -1.0, 1.0)
    # use series: psi(x) = log(x) - 1/(2x) - sum_{k=1}^inf B_{2k}/(2k x^{2k})
    # simpler: use the standard asymptotic / recurrence form
    # psi(x) for x>0:
    #   psi(x) = log(x) - 1/(2x) - sum_{k=1}^{K} B_{2k}/(2k) * x^{-(2k)}
    result = tl.log(z) - 0.5 / z
    x2 = z * z
    inv = 1.0 / x2
    # Bernoulli-based coefficients B_{2k}/(2k):
    # k=1: 1/6
    # k=2: -1/30
    # k=3: 1/42
    # k=4: -1/30
    # k=5: 5/66
    # k=6: -691/2730
    term = inv
    result = result + (1.0 / 6.0) * term
    term = term / x2
    result = result + (-1.0 / 30.0) * term
    term = term / x2
    result = result + (1.0 / 42.0) * term
    term = term / x2
    result = result + (-1.0 / 30.0) * term
    term = term / x2
    result = result + (5.0 / 66.0) * term
    term = term / x2
    result = result + (-691.0 / 2730.0) * term
    term = term / x2
    result = result + (7.0 / 6) * term
    term = term / x2
    result = result + (-3617.0 / 510) * term
    term = term / x2
    result = result + (43867.0 / 2470) * term
    term = term / x2
    result = result + (-174611.0 / 330) * term
    term = term / x2
    result = result + (854513.0 / 130) * term
    # reflection: psi(1-x) - psi(x) = pi * cot(pi x); for x<0 use psi(x) = psi(x+1) - 1/x
    # handle negative inputs by shifting up to positive then subtracting 1/k terms
    neg = x < 0
    # number of shifts needed to bring x into (0, 1]
    shifts = tl.where(neg, tl.ceil(-x).to(tl.int32), 0)
    # iterative shift: psi(x) = psi(x+n) - sum_{j=0}^{n-1} 1/(x+j)
    # For small integer negatives this is fine; do a bounded loop.
    acc = tl.zeros((), dtype=x.dtype)
    cur = x
    for j in range(0, 64):
        do = (shifts > j)
        acc += tl.where(do, 1.0 / cur, 0.0)
        cur += 1.0
    result = tl.where(neg, result - acc, result)
    # For x <= 0 exact integers the log/z form is invalid; but inputs are positive here.
    out = tl.cumsum(result, axis=0)
    tl.store(Out + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = max(16, triton.next_power_of_2(n))
        _digamma_cumsum_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out
