import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.abs(x)
    # digamma via series: psi(x) = ln(x) - 1/(2x) - sum_{k=1}^{K} B_{2k}/(2k x^{2k})
    # using expansion psi(x) = ln(x) - 1/(2x) - sum_{k=1} B_{2k}/(2k x^{2k})
    # For robustness use the asymptotic expansion with Stirling-like correction:
    # psi(x) = ln(x) - 1/(2x) - sum_{k=1}^{K} B_{2k}/(2k x^{2k})
    # Bernoulli numbers B2=1/6, B4=-1/30, B6=1/42, B8=-1/30, B10=5/66
    inv_x = 1.0 / x
    inv_x2 = inv_x * inv_x
    # series: -1/(2x) - (1/6)/(2 x^2) ... use standard digamma asymptotic
    result = tl.log(x) - 0.5 * inv_x
    result = result - (1.0 / 6.0) * inv_x2 * 0.5
    # Add higher order terms for accuracy
    result = result + (1.0 / 30.0) * inv_x2 * inv_x2 * (1.0 / 4.0)
    result = result - (1.0 / 42.0) * inv_x2 * inv_x2 * inv_x2 * (1.0 / 6.0)
    result = result + (1.0 / 30.0) * inv_x2 * inv_x2 * inv_x2 * inv_x2 * (1.0 / 8.0)
    result = result - (5.0 / 66.0) * inv_x2 * inv_x2 * inv_x2 * inv_x2 * inv_x2 * (1.0 / 10.0)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _abs_digamma_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
