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

    # Shift x up using recurrence: psi(x) = psi(x+n) - sum_{k=0}^{n-1} 1/(x+k)
    # Shift until x >= 8 for good asymptotic convergence.
    acc = tl.zeros([BLOCK], dtype=x.dtype)
    y = x
    # fixed number of shifts is fine; use a loop
    for _ in range(8):
        cond = y < 8.0
        # only add term where needed
        term = tl.where(cond, 1.0 / y, 0.0)
        acc = acc + term
        y = y + tl.where(cond, 1.0, 0.0)

    # asymptotic series for psi(y), y >= 8
    r = 1.0 / y
    r2 = r * r
    s = (1.0 / 6.0) * r
    s = s + (-1.0 / 30.0) * r2 * r
    s = s + (1.0 / 42.0) * r2 * r2 * r
    s = s + (-1.0 / 30.0) * r2 * r2 * r2
    s = s + (5.0 / 66.0) * r2 * r2 * r2 * r
    s = s + (-691.0 / 2730.0) * r2 * r2 * r2 * r2 * r
    s = s + (7.0 / 6.0) * r2 * r2 * r2 * r2 * r2 * r
    s = s + (-3617.0 / 510.0) * r2 * r2 * r2 * r2 * r2 * r2 * r
    result = tl.log(y) - 0.5 * r - s - acc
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
