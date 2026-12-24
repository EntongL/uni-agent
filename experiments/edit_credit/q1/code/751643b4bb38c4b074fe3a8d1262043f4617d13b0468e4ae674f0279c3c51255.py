import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _asin_series(t):
    # asin(t) = t * P(t^2) where P is a polynomial
    # Valid for |t| <= ~0.71 with good precision
    t2 = t * t
    # Horner form: P(u) = c0 + u*(c1 + u*(c2 + ...))
    c0 = 1.0
    c1 = 1.0 / 6.0
    c2 = 3.0 / 40.0
    c3 = 5.0 / 112.0
    c4 = 35.0 / 1152.0
    c5 = 63.0 / 2816.0
    c6 = 231.0 / 13312.0
    c7 = 143.0 / 10240.0
    c8 = 715.0 / 55296.0
    c9 = 429.0 / 34304.0
    c10 = 6435.0 / 557056.0
    p = c10
    p = p * t2 + c9
    p = p * t2 + c8
    p = p * t2 + c7
    p = p * t2 + c6
    p = p * t2 + c5
    p = p * t2 + c4
    p = p * t2 + c3
    p = p * t2 + c2
    p = p * t2 + c1
    p = p * t2 + c0
    return t * p


@triton.jit
def _acos_triu_kernel(x_ptr, out_ptr, B, M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = rm < M
    n_mask = rn < N
    mask = m_mask[:, None] & n_mask[None, :]

    x_off = pid_b * M * N + rm[:, None] * N + rn[None, :]
    val = tl.load(x_ptr + x_off, mask=mask, other=0.0)

    PI_HALF = 1.5707963267948966

    # Branch 1: x <= 0.5, acos(x) = pi/2 - asin(x), x^2 <= 0.25
    acos1 = PI_HALF - _asin_series(val)

    # Branch 2: x > 0.5, acos(x) = 2*asin(sqrt((1-x)/2)), z^2 <= 0.25
    z_sq = (1.0 - val) * 0.5
    z = tl.sqrt(z_sq)
    acos2 = 2.0 * _asin_series(z)

    use_b1 = (val <= 0.5)
    val = tl.where(use_b1, acos1, acos2)

    # triu: zero out lower triangle
    triu_mask = (rn[None, :] >= rm[:, None]).to(val.dtype)
    val = val * triu_mask

    tl.store(out_ptr + x_off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        B, M, N = x.shape[0], x.shape[1], x.shape[2]
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (B, triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _acos_triu_kernel[grid](x, out, B, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
