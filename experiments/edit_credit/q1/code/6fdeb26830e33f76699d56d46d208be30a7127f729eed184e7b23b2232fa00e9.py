import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.abs(x)
    # digamma via asymptotic / reflection. Use series:
    # digamma(z) for z > 0. For small z use recurrence to shift up.
    # digamma(z) = digamma(z + n) - sum_{k=0}^{n-1} 1/(z + k)
    # For z + n large, use asymptotic expansion:
    # psi(w) ~ log(w) - 1/(2w) - 1/(12 w^2) + 1/(120 w^4) - 1/(252 w^6)
    y = x
    # shift until y >= 8
    n_shift = 0
    while tl.max(y) < 8.0:
        y = y + 1.0
        n_shift = n_shift + 1
    # sum of 1/(x + k) for k in 0..n_shift-1
    k = tl.arange(0, 16)
    kmask = k < n_shift
    inv_sum = tl.sum(tl.where(kmask, 1.0 / (x + k), 0.0), axis=0)
    # asymptotic for y
    w = y
    psi = tl.log(w) - 1.0 / (2.0 * w) - 1.0 / (12.0 * w * w) \
        + 1.0 / (120.0 * w * w * w * w) - 1.0 / (252.0 * w * w * w * w * w * w)
    result = psi - inv_sum
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = ((n + BLOCK - 1) // BLOCK,)
        _abs_digamma_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
