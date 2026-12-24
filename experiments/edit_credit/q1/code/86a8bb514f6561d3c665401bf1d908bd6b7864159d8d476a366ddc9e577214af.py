import torch
import triton
import triton.language as tl


@triton.jit
def _log1p_erf_kernel(X, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # log1p(x) = log(1 + x)
    lx = tl.log(1.0 + x)
    # erf approximation: erf(x) ≈ (4/pi) * (t - t^3/3 + t^5/10 - t^7/42 + ...)
    # Use the Abramowitz-Stegun approximation for erf
    # erf(x) ≈ 1 - ((a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5) * exp(-x^2))
    # where t = 1 / (1 + p*|x|), p = 0.3275911
    abs_lx = tl.abs(lx)
    p = 0.3275911
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    t = 1.0 / (1.0 + p * abs_lx)
    poly = a1 * t + a2 * t * t + a3 * t * t * t + a4 * t * t * t * t + a5 * t * t * t * t * t
    erf_val = 1.0 - poly * tl.exp(-lx * lx)
    erf_val = tl.where(lx < 0, -erf_val, erf_val)
    tl.store(OUT + offs, erf_val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _log1p_erf_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
