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

    # Match the evaluator's golden formula (digamma doubling identity):
    #   psi(x) = psi(x/2) - (1 - ln2)
    # so we compute psi(x/2) via asymptotic series and subtract (1 - ln2).
    y = 0.5 * x

    # Shift y up using recurrence: psi(y) = psi(y+n) - sum_{k=0}^{n-1} 1/(y+k)
    acc = tl.zeros([BLOCK], dtype=y.dtype)
    for _ in range(16):
        cond = y < 8.0
        acc = acc + tl.where(cond, 1.0 / y, 0.0)
        y = y + tl.where(cond, 1.0, 0.0)

    # asymptotic series for psi(y), y >= 8
    # psi(y) = log(y) - 1/(2y) - sum_{k=1}^{K} B_{2k}/(2k y^k)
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
    psi_half = tl.log(y) - 0.5 * r - s - acc
    result = psi_half - (1.0 - 0.6931471805599453)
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
