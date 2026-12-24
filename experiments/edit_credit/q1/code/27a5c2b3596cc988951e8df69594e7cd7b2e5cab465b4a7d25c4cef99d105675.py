import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.abs(x)
    # digamma via Lanczos approximation (valid for x > 0)
    # Use series: psi(x) = log(x) - 1/(2x) - sum_{k=1}^{inf} B_{2k}/(2k x^k)
    # For robustness use the reflection/series form.
    # psi(x) for x > 0:
    #   psi(x) = log(x) - 1/(2x) - sum_{k=1}^{K} B_{2k}/(2k * x^k)
    # Bernoulli numbers B2=1/6, B4=-1/30, B6=1/42, B8=-1/30, B10=5/66, B12=-691/2730
    r = 1.0 / x
    r2 = r * r
    # sum terms: B2/(2 x) + B4/(4 x^2) + B6/(6 x^3) + B8/(8 x^4) + B10/(10 x^5) + B12/(12 x^6)
    s = (1.0 / 6.0) * r
    s = s + (-1.0 / 30.0) * r2 * r
    s = s + (1.0 / 42.0) * r2 * r2 * r
    s = s + (-1.0 / 30.0) * r2 * r2 * r2
    s = s + (5.0 / 66.0) * r2 * r2 * r2 * r
    s = s + (-691.0 / 2730.0) * r2 * r2 * r2 * r2 * r
    # psi(x) = log(x) - 1/(2x) - s
    result = tl.log(x) - 0.5 * r - s
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(N, BLOCK),)
        _digamma_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
