import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(X, Out, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=1.0)
    # digamma via asymptotic expansion (valid for x > 0)
    # psi(x) = log(x) - 1/(2x) - sum_{k=1}^{K} B_{2k}/(2k) * x^{-(2k)}
    result = tl.log(x) - 0.5 / x
    x2 = x * x
    term = 1.0 / x2
    result = result + (1.0 / 6.0) * term
    term = term / x2
    result = result + (-1.0 / 30.0) * term
    term = term / x2
    result = result + (1.0 / 42.0) * term
    term = term / x2
    result = result + (-1.0 / 30.0) * term
    term = term / x2
    result = result + (5.0 / 66.0) * term
    term = term / x2
    result = result + (-691.0 / 2730.0) * term
    term = term / x2
    result = result + (7.0 / 6.0) * term
    term = term / x2
    result = result + (-3617.0 / 510.0) * term
    term = term / x2
    result = result + (43867.0 / 2470.0) * term
    term = term / x2
    result = result + (-174611.0 / 330.0) * term
    term = term / x2
    result = result + (854513.0 / 130.0) * term
    # manual inclusive prefix sum (fp64-safe): out[i] = sum_{j<=i} result[j]
    # lower-triangular mask M[i,j] = (j <= i) & (j < N)
    i = offs[:, None]
    j = offs[None, :]
    tri = (j <= i) & (j < N)
    # result broadcast along rows: result_j for each column j
    rj = tl.where(j < N, tl.broadcast_to(result[None, :], tri), 0.0)
    out = tl.sum(tl.where(tri, rj, 0.0), axis=1)
    tl.store(Out + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = max(16, triton.next_power_of_2(n))
        _digamma_cumsum_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out
