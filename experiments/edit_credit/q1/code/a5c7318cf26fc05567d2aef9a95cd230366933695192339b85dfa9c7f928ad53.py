import torch
import triton
import triton.language as tl


@triton.jit
def _digamma(x):
    # psi(x) via the reflection/recurrence reduction to psi(y) with y >= 1,
    # then the asymptotic expansion psi(y) ~ ln(y) - 1/(2y) - sum B2k/(2k y^2k).
    # Reflection: psi(x) = psi(1-x) - pi / sin(pi x).  psi(1-x) is reduced to
    # an argument >= 1 using the forward recurrence.
    q = tl.floor(x).to(tl.int32)
    f = x - q.to(tl.float32)
    one_minus_f = 1.0 - f
    # m = smallest integer with one_minus_f + m >= 1
    m = (q.to(tl.int32) // 10) * 10
    if one_minus_f < 1.0:
        m += 1
    y = one_minus_f + m.to(tl.float32)
    # forward recurrence: psi(y) = psi(one_minus_f) + sum_{k=0}^{m-1} 1/(one_minus_f + k)
    k = 0
    s = 0.0
    while k < m:
        s += 1.0 / (one_minus_f + k.to(tl.float32))
        k += 1
    inv_y = 1.0 / y
    inv_y2 = inv_y * inv_y
    series = (
        1.0 / 2.0
        + inv_y2 * (1.0 / 6.0
                    - inv_y2 * (1.0 / 30.0
                                + inv_y2 * (1.0 / 42.0
                                            - inv_y2 * (1.0 / 30.0
                                                        + inv_y2 * (5.0 / 66.0
                                                                    - inv_y2 * (691.0 / 2730.0)))))))
    psi_one_minus_f = tl.log(y) - series * inv_y - s
    # psi(x) = psi(1-x) - pi / sin(pi x)
    psi_x = psi_one_minus_f - (3.141592653589793 / tl.sin(3.141592653589793 * x))
    return psi_x


@triton.jit
def _abs_digamma_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.abs(x)
    y = _digamma(x)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        block = 256
        grid = (triton.cdiv(n, block),)
        _abs_digamma_kernel[grid](x, out, n, BLOCK=block)
        return out
