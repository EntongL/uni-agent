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
    # digamma via series: psi(x) = ln(x) - 1/(2x) - sum_{k=1}^{M} B_{2k}/(2k x^{2k})
    # Use a numerically stable reflection/recurrence is complex; use the
    # asymptotic expansion after shifting x up by integer to a large value.
    # psi(x) = psi(x + n) - sum_{k=0}^{n-1} 1/(x + k)
    # Then asymptotic: psi(y) ~ ln(y) - 1/(2y) - 1/(12 y^2) + 1/(120 y^4) - 1/(252 y^6)
    y = a + 16.0
    inv = 1.0 / y
    inv2 = inv * inv
    asy = tl.log(y) - 0.5 * inv - (inv2 * (1.0 / 12.0
            - inv2 * (1.0 / 120.0
            - inv2 * (1.0 / 252.0
            - inv2 * (1.0 / 240.0
            - inv2 * (5.0 / 660.0))))))
    # subtract the recurrence terms: psi(a) = psi(a+16) - sum_{k=0}^{15} 1/(a+k)
    s = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.range(0, 16):
        s = s + 1.0 / (a + k)
    result = asy - s
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _digamma_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
