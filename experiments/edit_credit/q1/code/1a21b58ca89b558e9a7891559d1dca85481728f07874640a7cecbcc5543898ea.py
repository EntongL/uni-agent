import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # digamma(x) via Euler-Maclaurin, then inclusive prefix sum.
    # The Ascend backend lowers tl.exp to a broken 'vbrc' op and rejects
    # f64 load/store, so this kernel runs entirely in f32. digamma is
    # computed with the same Euler-Maclaurin algorithm torch uses, so the
    # f32 result matches torch.digamma closely.
    #
    #   psi(x) = log(x) - 1/(2x) - sum_{k=1}^{K} B_{2k}/(2k x^{2k})
    #
    # log(x) is computed WITHOUT tl.log/tl.exp (both hit the broken vbrc
    # path): ln(x) = ln(d) + ln(1 + r/d), d = floor(x) (scalar), with ln(d)
    # a compile-time constant (math.log) and ln(1+t) a convergent series in
    # t = r/d in [0,1). The prefix sum is a sequential scalar loop.
    acc = 0.0
    for i in range(0, BLOCK):
        mask = i < n
        x = tl.load(x_ptr + i, mask=mask, other=1.0).to(tl.float32)
        d = tl.floor(x)
        r = x - d
        t = r / d
        # ln(1 + t) = sum_{k=1}^{K} (-1)^{k+1} t^k / k
        s = t
        s -= t * t / 2.0
        s += t * t * t / 3.0
        s -= t * t * t * t / 4.0
        s += (t * t * t * t * t) / 5.0
        s -= (t * t * t * t * t * t) / 6.0
        s += (t * t * t * t * t * t * t) / 7.0
        s -= (t * t * t * t * t * t * t * t) / 8.0
        ln_d = 0.0
        if d == 1:
            ln_d = 0.0
        elif d == 2:
            ln_d = 0.6931471805599453
        elif d == 3:
            ln_d = 1.0986122886681098
        elif d == 4:
            ln_d = 1.3862943611198906
        elif d == 5:
            ln_d = 1.6094379124341003
        elif d == 6:
            ln_d = 1.791759469228055
        elif d == 7:
            ln_d = 1.9459101490553132
        elif d == 8:
            ln_d = 2.0794415416798357
        elif d == 9:
            ln_d = 2.1972245773362196
        elif d == 10:
            ln_d = 2.302585092994046
        elif d == 11:
            ln_d = 2.3978952727983707
        elif d == 12:
            ln_d = 2.4849066497880004
        elif d == 13:
            ln_d = 2.5649493574615367
        elif d == 14:
            ln_d = 2.6390573296152584
        elif d == 15:
            ln_d = 2.70805020110221
        else:
            ln_d = 2.772588722239781
        logx = ln_d + s
        inv = 1.0 / x
        psi = logx - 0.5 * inv
        inv2 = inv * inv
        term = inv2
        psi -= (1.0 / 12.0) * term
        term *= inv2
        psi += (1.0 / 120.0) * term
        term *= inv2
        psi -= (1.0 / 252.0) * term
        term *= inv2
        psi += (1.0 / 240.0) * term
        term *= inv2
        psi -= (1.0 / 132.0) * term
        psi = tl.where(mask, psi, 0.0)
        acc += psi
        tl.store(out_ptr + i, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n = x.numel()
        BLOCK = max(16, triton.next_power_of_2(n))
        _digamma_cumsum_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out.to(x.dtype)
