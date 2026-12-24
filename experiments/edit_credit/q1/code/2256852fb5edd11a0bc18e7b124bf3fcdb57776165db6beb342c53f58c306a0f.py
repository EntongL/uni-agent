import torch
import triton
import triton.language as tl


@triton.jit
def _asin_poly(t):
    # asin(t) Taylor series, valid and accurate for |t| <= ~0.71
    t2 = t * t
    # coefficients: (2n choose n) / (4^n (2n+1))
    p = t * (1.0
             + t2 * (0.16666666666666666
             + t2 * (0.075
             + t2 * (0.04464285714285714
             + t2 * (0.03038194444444444
             + t2 * (0.02237215909090909
             + t2 * (0.017343055555555556
             + t2 * (0.013793103448275862
             + t2 * (0.011261869318870449
             + t2 * (0.009355548164874552
             + t2 * (0.007916666666666666
             + t2 * (0.00678201610932116
             + t2 * (0.00586332815583898
             + t2 * (0.00511499093119593
             + t2 * (0.004504504504504505
             + t2 * (0.003999100309833956
             + t2 * (0.003570005922028053)))))))))))))))
    return p


@triton.jit
def _expm1_acos_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.exp(x) - 1.0
    # Clamp to valid acos domain [-1, 1]
    y = tl.minimum(tl.maximum(y, -1.0), 1.0)
    # Range reduction so asin argument is in [0, sqrt(0.5)]:
    #   y >= 0: acos(y) = 2 * asin(sqrt((1 - y) / 2))
    #   y <  0: acos(y) = pi - 2 * asin(sqrt((1 + y) / 2))
    pos = y >= 0.0
    arg = tl.where(pos, (1.0 - y) * 0.5, (1.0 + y) * 0.5)
    s = tl.sqrt(tl.maximum(arg, 0.0))
    a = _asin_poly(s)
    result = tl.where(pos, 2.0 * a, 3.141592653589793 - 2.0 * a)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _expm1_acos_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
