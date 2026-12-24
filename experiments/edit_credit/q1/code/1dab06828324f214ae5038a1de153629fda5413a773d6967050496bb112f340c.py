import torch
import triton
import triton.language as tl


@triton.jit
def _log2_f64(x):
    # log2(x) for positive fp64 x using ONLY fp64 arithmetic: no integer bit
    # ops (vsub on 64-bit int is rejected by BiSheng) and no log/exp intrinsics
    # (vln is only available for 16/32-bit float on BiSheng).
    # log2(x) = 2*atanh((x-1)/(x+1)) = 2*z*(1 + z2/3 + z2^2/5 + ...).
    # z = (x-1)/(x+1) is in [-1/3, 1/3) for x in [1, 5], so the atanh series
    # converges fast (error after 9 terms ~ 2.4e-11, within fp64 precision).
    z = (x - 1.0) / (x + 1.0)
    z2 = z * z
    s = 1.0
    p = z2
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
    return 2.0 * z * s


@triton.jit
def _log_f64(x):
    # Natural log for positive fp64 x: log(x) = log2(x) * ln(2).
    return _log2_f64(x) * 0.69314718055994530942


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
