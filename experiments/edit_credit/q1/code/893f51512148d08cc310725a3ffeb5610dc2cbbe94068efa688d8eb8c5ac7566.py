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
    # Shift to y >= 16 so the truncated asymptotic tail is far below tolerance.
    acc = tl.zeros([BLOCK], dtype=x.dtype)
    y = x
    for _ in range(16):
        cond = y < 16.0
        acc = acc + tl.where(cond, 1.0 / y, 0.0)
        y = y + tl.where(cond, 1.0, 0.0)

    # asymptotic series for psi(y), y >= 16
    # psi(y) = log(y) - 1/(2y) - sum_{k=1}^{K} B_{2k}/(2k y^k)
    # terms (k=1..9): 1/6, -1/30, 1/42, -1/30, 5/66, -691/2730, 7/6, -3617/510, 43867/798
    r = 1.0 / y
    r2 = r * r
    p = r
    s = 0.16666666666666666 * p
    p = p * r2
    s = s + (-0.03333333333333333) * p
    p = p * r2
    s = s + 0.023809523809523808 * p
    p = p * r2
    s = s + (-0.03333333333333333) * p
    p = p * r2
    s = s + 0.07575757575757576 * p
    p = p * r2
    s = s + (-0.2531135531135531) * p
    p = p * r2
    s = s + 1.1666666666666667 * p
    p = p * r2
    s = s + (-7.092156862745098) * p
    p = p * r2
    s = s + 54.971177944862154 * p
    p = p * r2
    s = s + (-529.1242424242424) * p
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
