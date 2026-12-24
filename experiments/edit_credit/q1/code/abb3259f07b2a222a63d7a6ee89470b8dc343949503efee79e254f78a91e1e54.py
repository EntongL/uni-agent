import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    a = tl.abs(x)
    # Shift up via recurrence psi(z) = psi(z+1) - 1/z until z is large,
    # then use the asymptotic expansion.
    z = a
    result = tl.zeros_like(z)
    for _ in range(12):
        result = result - 1.0 / z
        z = z + 1.0
    # Asymptotic: psi(z) ~ ln(z) - 1/(2z) - sum B_{2k}/(2k z^{2k})
    result = result + tl.log(z) - 1.0 / (2.0 * z)
    inv = 1.0 / (z * z)
    result = result - (1.0 / 12.0) * inv
    inv2 = inv * inv
    result = result - (1.0 / 120.0) * inv2
    inv3 = inv2 * inv
    result = result + (1.0 / 252.0) * inv3
    inv4 = inv3 * inv
    result = result - (1.0 / 240.0) * inv4
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        block = 256
        grid = (triton.cdiv(n, block),)
        _digamma_kernel[grid](x, out, n, BLOCK=block)
        return out
