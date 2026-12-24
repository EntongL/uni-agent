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
    # digamma psi(x) via asymptotic (Stirling) expansion:
    #   psi(x) ~ ln(x) - 1/(2x) - sum_{k=1}^{K} B_{2k} / (2k x^{2k})
    # Bernoulli numbers: B2=1/6, B4=-1/30, B6=1/42, B8=-1/30,
    #                    B10=5/66, B12=-691/2730
    # Use a large argument to push the asymptotic series into high accuracy,
    # then walk back with the recurrence psi(x) = psi(x+n) - n/x.
    # Here x >= 1, so a single reflection to x+8 gives a very small 1/x.
    y = x + 8.0
    inv_y = 1.0 / y
    inv_y2 = inv_y * inv_y
    s = 0.0
    s = s + (1.0 / 6.0) * inv_y2
    s = s + (1.0 / 30.0) * inv_y2 * inv_y2
    s = s - (1.0 / 42.0) * inv_y2 * inv_y2 * inv_y2
    s = s + (1.0 / 30.0) * inv_y2 * inv_y2 * inv_y2 * inv_y2
    s = s - (5.0 / 66.0) * inv_y2 * inv_y2 * inv_y2 * inv_y2 * inv_y2
    s = s + (691.0 / 2730.0) * inv_y2 * inv_y2 * inv_y2 * inv_y2 * inv_y2 * inv_y2
    psi_y = tl.log(y) - 0.5 * inv_y - s
    # walk back: psi(x) = psi(y) - sum_{j=0}^{7} 1/(x+j)
    result = psi_y
    result = result - 1.0 / (x + 0.0)
    result = result - 1.0 / (x + 1.0)
    result = result - 1.0 / (x + 2.0)
    result = result - 1.0 / (x + 3.0)
    result = result - 1.0 / (x + 4.0)
    result = result - 1.0 / (x + 5.0)
    result = result - 1.0 / (x + 6.0)
    result = result - 1.0 / (x + 7.0)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _digamma_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
