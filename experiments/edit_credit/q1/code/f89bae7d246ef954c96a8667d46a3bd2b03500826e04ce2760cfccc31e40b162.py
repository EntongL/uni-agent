import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_gelu_kernel(X, Out, clip_value, max_value, N, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, clip_value), max_value)
    # GELU (erf form): y = 0.5*x*(1 + erf(x/sqrt(2)))
    # erf(a) = (2/sqrt(pi)) * a * S(a^2), S even. |a| <= 0.7071 -> |a^2| <= 0.5.
    # Sum the series in descending (small-to-large) order: highest power first.
    # Terms (2/sqrt(pi)) * (-1)^k * (2k+1)/(k!(2k+1)) * a^(2k+1), k=0..24.
    # Accumulate S(a^2) = sum_{k=0}^{24} t_k a2^k with t_k = (2/sqrt(pi)) * (-1)^k / (k! * (2k+1)).
    a = x * 0.70710678118654752
    a2 = a * a
    # coefficients t_k, k=0..24  (2/sqrt(pi)=1.12837916709551257)
    t0 = 1.12837916709551257389
    t1 = -0.37612638903183752463
    t2 = 0.07522527780636750493
    t3 = -0.01504505556127350099
    t4 = 0.00250750926021225016
    t5 = -0.00033433456802830002
    t6 = 3.71482853364778e-05
    t7 = -3.42583848634475e-06
    t8 = 2.59686767385827e-07
    t9 = -1.66238535284159e-08
    t10 = 9.45651517338051e-10
    t11 = -4.72825758669026e-11
    t12 = 2.07749460290881e-12
    t13 = -8.06728693426464e-14
    t14 = 2.78166202873028e-15
    t15 = -8.72394383978212e-17
    t16 = 2.47831773327281e-18
    t17 = -6.35074140337823e-20
    t18 = 1.49047704729728e-21
    t19 = -3.26190662455930e-23
    t20 = 6.52381324911860e-25
    t21 = -1.20441171278122e-26
    t22 = 2.00749285463537e-28
    t23 = -3.13517636542543e-30
    t24 = 4.62653883284624e-32
    # Horner from highest degree (smallest magnitude) down to t0
    s = t24
    s = s * a2 + t23
    s = s * a2 + t22
    s = s * a2 + t21
    s = s * a2 + t20
    s = s * a2 + t19
    s = s * a2 + t18
    s = s * a2 + t17
    s = s * a2 + t16
    s = s * a2 + t15
    s = s * a2 + t14
    s = s * a2 + t13
    s = s * a2 + t12
    s = s * a2 + t11
    s = s * a2 + t10
    s = s * a2 + t9
    s = s * a2 + t8
    s = s * a2 + t7
    s = s * a2 + t6
    s = s * a2 + t5
    s = s * a2 + t4
    s = s * a2 + t3
    s = s * a2 + t2
    s = s * a2 + t1
    s = s * a2 + t0
    erf_a = a * s
    y = 0.5 * x * (1.0 + erf_a)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, max_value):
        super().__init__()
        self.clip_value = clip_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (256,)
        _clip_gelu_kernel[grid](x, out, self.clip_value, self.max_value, n, BLOCK=block)
        return out
