import torch
import triton
import triton.language as tl


@triton.jit
def _digamma(x):
    # psi(x) via asymptotic expansion after shifting the argument up.
    # Recurrence: psi(x) = psi(x + m) - sum_{k=0}^{m-1} 1/(x + k)
    # Asymptotic: psi(z) ~ log(z) - 1/(2z) - sum_{k=1}^{K} B_{2k}/(2k z^{2k})
    m = tl.where(x < 10.0, 10 - tl.floor(x).to(tl.int32), 0)
    z = x + m.to(tl.float32)
    # recurrence sum sum_{k=0}^{m-1} 1/(x+k) via inclusive prefix sum
    ks = tl.arange(0, 16)
    term = tl.where(ks < m, 1.0 / (x + ks.to(tl.float32)), 0.0)
    prefix = tl.cumsum(term, axis=0)
    s = tl.sum(tl.where(ks == (m - 1), prefix, 0.0), axis=0)
    inv_z = 1.0 / z
    inv_z2 = inv_z * inv_z
    # Bernoulli-based asymptotic series
    series = (
        1.0 / 2.0
        + inv_z2 * (1.0 / 6.0
                    - inv_z2 * (1.0 / 30.0
                                + inv_z2 * (1.0 / 42.0
                                            - inv_z2 * (1.0 / 30.0
                                                        + inv_z2 * (5.0 / 66.0
                                                                    - inv_z2 * (691.0 / 2730.0)))))))
    return tl.log(z) - series * inv_z - s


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
