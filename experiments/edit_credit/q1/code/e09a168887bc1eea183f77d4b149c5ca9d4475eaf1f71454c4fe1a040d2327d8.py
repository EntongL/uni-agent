import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _atan_series(s):
    # atan(s) = s - s^3/3 + s^5/5 - s^7/7 + ... (alternating), |s| <= 0.5
    s2 = s * s
    # Horner over odd powers: s * (1 + s2*(-1/3 + s2*(1/5 + s2*(-1/7 + s2*(1/9 + s2*(-1/11 + s2*(1/13 + s2*(-1/15 + s2/17))))))))
    p = 0.058823529411764705          # 1/17
    p = p * s2 - 0.066666666666666666  # -1/15
    p = p * s2 + 0.076923076923076927  # 1/13
    p = p * s2 - 0.09090909090909091   # -1/11
    p = p * s2 + 0.11111111111111111   # 1/9
    p = p * s2 - 0.14285714285714285   # -1/7
    p = p * s2 + 0.20000000000000000   # 1/5
    p = p * s2 - 0.33333333333333333   # -1/3
    p = p * s2 + 1.0
    return s * p


@triton.jit
def _acos_core(x):
    # acos(x) = 2 * atan(sqrt((1-x)/(1+x))),  x in [-1, 1]
    one = 1.0
    num = one - x
    den = one + x
    den = tl.where(den == 0.0, 1e-30, den)
    t = tl.sqrt(num / den)
    pi_over_4 = 0.785398163397448309615660845819875721

    low = t <= 0.5
    atan_low = _atan_series(t)
    u = (t - one) / (t + one)
    atan_high = pi_over_4 + _atan_series(u)
    at = tl.where(low, atan_low, atan_high)
    return 2.0 * at


@triton.jit
def _acos_triu_kernel(X, OUT, B, M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    base = pid_b * M * N
    x_ptrs = X + base + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs)

    a = _acos_core(x)

    # triu on the last two dims: keep where col >= row (n >= m)
    mask = (offs_n[None, :] >= offs_m[:, None])
    a = tl.where(mask, a, 0.0)

    out_ptrs = OUT + base + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, a)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        if x.dim() == 2:
            B, M, N = 1, x.shape[0], x.shape[1]
        else:
            B, M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), B)
        _acos_triu_kernel[grid](x, out, B, M, N,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out


Model = ModelNew
