import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # digamma via Euler-Maclaurin expansion for positive real x
    # psi(x) = ln(x) - 1/(2x) - sum_{k=1}^{K} B_{2k}/(2k x^{2k})
    # For x >= 1 this converges quickly. Use a few Bernoulli terms.
    # B2=1/6, B4=-1/30, B6=1/42, B8=-1/30, B10=5/66
    y = x.to(tl.float64)
    inv = 1.0 / y
    psi = tl.log(y) - 0.5 * inv
    inv2 = inv * inv
    term = inv2
    # -B2/(2 x^2) = -(1/6)/(2 x^2) = -1/12 x^-2
    psi -= (1.0 / 12.0) * term
    term *= inv2
    # -B4/(4 x^4) = -(-1/30)/(4 x^4) = 1/120 x^-4
    psi += (1.0 / 120.0) * term
    term *= inv2
    # -B6/(6 x^6) = -(1/42)/(6 x^6) = -1/252 x^-6
    psi -= (1.0 / 252.0) * term
    term *= inv2
    # -B8/(8 x^8) = -(-1/30)/(8 x^8) = 1/240 x^-8
    psi += (1.0 / 240.0) * term
    term *= inv2
    # -B10/(10 x^10) = -(5/66)/(10 x^10) = -1/132 x^-10
    psi -= (1.0 / 132.0) * term
    result = tl.cumsum(psi, axis=0)
    tl.store(out_ptr + offs, result, mask=mask)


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
