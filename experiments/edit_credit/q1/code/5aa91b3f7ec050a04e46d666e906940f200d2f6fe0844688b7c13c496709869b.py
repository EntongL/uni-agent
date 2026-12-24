import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.abs(x)
    # digamma via series: psi(x) = ln(x) - 1/(2x) - sum_{k=1}^{K} B_{2k}/(2k x^{2k})
    # Use a stable approximation for x > 0.
    # For small x, shift up: psi(x) = psi(x + m) - sum_{k=0}^{m-1} 1/(x + k)
    m = 8
    y = x
    # shift loop to move y >= m
    for _ in range(0, 1):
        y = x + m
    # subtract the shift terms
    for k in range(0, m):
        y = y - 1.0 / (x + k)
    # asymptotic expansion for psi(y), y large
    r = 1.0 / y
    r2 = r * r
    # psi(y) ~ ln(y) - 1/(2y) - 1/(12 y^2) + 1/(120 y^4) - 1/(252 y^6) + 1/(240 y^8)
    result = tl.log(y) - 0.5 * r - (r2 / 12.0) + (r2 * r2 / 120.0) - (r2 * r2 * r2 / 252.0) + (r2 * r2 * r2 * r2 / 240.0)
    tl.store(Out + offs, result, mask=mask)


def _digamma(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    BLOCK = 256
    grid = (triton.cdiv(n, BLOCK),)
    _digamma_kernel[grid](x, out, n, BLOCK=BLOCK)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _digamma(x)
