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
    # digamma via series: psi(a) = psi(a + n) - sum_{k=0}^{n-1} 1/(a + k)
    # shift until a is large, then use asymptotic expansion
    result = tl.zeros([BLOCK], dtype=tl.float32)
    # add back the subtracted terms
    n = 10
    for k in tl.range(0, n):
        result -= 1.0 / (a + k)
    a = a + n
    # asymptotic expansion for large a
    # psi(a) ~ log(a) - 1/(2a) - 1/(12 a^2) + 1/(120 a^4) - 1/(252 a^6)
    inv = 1.0 / a
    inv2 = inv * inv
    result += tl.log(a) - 0.5 * inv - (inv2 / 12.0) + (inv2 * inv2 / 120.0) - (inv2 * inv2 * inv2 / 252.0)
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
