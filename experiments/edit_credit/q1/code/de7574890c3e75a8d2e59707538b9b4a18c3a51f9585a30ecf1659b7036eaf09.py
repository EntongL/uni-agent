import torch
import triton
import triton.language as tl


@triton.jit
def _log_f64(x):
    # Natural log for positive fp64 x, using only fp64 arithmetic + int bit ops.
    # Range reduction: x = m * 2^e with m in [0.5, 1).
    # log(x) = log(m) + e * ln(2).
    # log(m) via minimax polynomial on m in [0.5, 1).
    b = x.to(tl.int64, bitcast=True)
    exp = ((b >> 52) & 0x7FF).to(tl.float64) - 1023.0
    # mantissa in [1, 2): clear exponent, set to 2^0
    mant = ((b & 0x000FFFFFFFFFFFFF) | 0x3FF0000000000000).to(tl.float64, bitcast=True)
    # We want m in [0.5, 1): use m = mant / 2, and adjust exponent by +1
    e = exp + 1.0
    m = mant * 0.5  # m in [0.5, 1)
    # Compute log(m) for m in [0.5, 1) using y = (m - 1) in [-0.5, 0)
    # Use series around 1: log(1+y) = y - y^2/2 + y^3/3 - ... converges slowly at y=-0.5.
    # Better: use atanh form. Let m in [0.5,1). Use log(m) = 2*atanh((m-1)/(m+1)).
    # atanh(z) = z + z^3/3 + z^5/5 + ... with z=(m-1)/(m+1) in [-1/3, 0). Fast convergence.
    z = (m - 1.0) / (m + 1.0)
    z2 = z * z
    # atanh(z) = z * (1 + z2/3 + z2^2/5 + z2^3/7 + ... )
    s = 1.0
    p = z2
    # sum terms z2^k / (2k+1) for k=0..K
    # unroll fixed terms
    s = s + p / 3.0
    p = p * z2
    s = s + p / 5.0
    p = p * z2
    s = s + p / 7.0
    p = p * z2
    s = s + p / 9.0
    p = p * z2
    s = s + p / 11.0
    p = p * z2
    s = s + p / 13.0
    p = p * z2
    s = s + p / 15.0
    p = p * z2
    s = s + p / 17.0
    p = p * z2
    s = s + p / 19.0
    p = p * z2
    s = s + p / 21.0
    p = p * z2
    s = s + p / 23.0
    p = p * z2
    s = s + p / 25.0
    logm = 2.0 * z * s
    LN2 = 0.69314718055994530942
    return logm + e * LN2


@triton.jit
def _digamma(x):
    # digamma via asymptotic expansion (valid for x > 0), scalar fp64
    r = _log_f64(x) - 0.5 / x
    x2 = x * x
    t = 1.0 / x2
    r = r + (1.0 / 6.0) * t
    t = t / x2
    r = r + (-1.0 / 30.0) * t
    t = t / x2
    r = r + (1.0 / 42.0) * t
    t = t / x2
    r = r + (-1.0 / 30.0) * t
    t = t / x2
    r = r + (5.0 / 66.0) * t
    t = t / x2
    r = r + (-691.0 / 2730.0) * t
    t = t / x2
    r = r + (7.0 / 6.0) * t
    t = t / x2
    r = r + (-3617.0 / 510.0) * t
    t = t / x2
    r = r + (43867.0 / 2470.0) * t
    t = t / x2
    r = r + (-174611.0 / 330.0) * t
    t = t / x2
    r = r + (854513.0 / 130.0) * t
    return r


@triton.jit
def _digamma_cumsum_kernel(X, Out, N):
    # sequential inclusive prefix sum; scalar fp64 ops only
    acc = tl.zeros((), dtype=tl.float64)
    for idx in range(0, N):
        v = tl.load(X + idx)
        acc = acc + _digamma(v)
        tl.store(Out + idx, acc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        _digamma_cumsum_kernel[(1,)](x, out, n)
        return out
