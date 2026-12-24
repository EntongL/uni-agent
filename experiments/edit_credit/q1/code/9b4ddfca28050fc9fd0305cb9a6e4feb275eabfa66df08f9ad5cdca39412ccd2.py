import torch
import triton
import triton.language as tl


@triton.jit
def _digamma(x):
    # Lanczos approximation of the digamma function psi(x) for x > 0.
    g = 8.0
    # Coefficients for the series term sum_{n=1}^{g} c_n / (x + n - 1)
    c0 = 0.99999999999980993
    c1 = 57.1562356658629
    c2 = -59.59796035547549
    c3 = 14.13609797474174
    c4 = -0.4919138165167626
    c5 = 0.3399464998481188
    c6 = 0.062676497580344
    c7 = -0.000381081395016
    c8 = 0.000001481039069

    # Shift x so that the argument to log is large (x + g - 0.5)
    # psi(x) = log(x + g - 0.5) - (2*g - 0.5 + x) / (2*(x + g - 0.5))
    #          - sum_{n=1}^{g} c_n / (x + n - 1) ... but use standard form:
    # psi(x) = log(t) - 0.5/t - sum_{n=1}^{g} c_n / (x + n - 1)  where t = x + g - 0.5
    t = x + g - 0.5
    result = tl.log(t) - 0.5 / t
    result = result - c1 / (x + 0.0)
    result = result - c2 / (x + 1.0)
    result = result - c3 / (x + 2.0)
    result = result - c4 / (x + 3.0)
    result = result - c5 / (x + 4.0)
    result = result - c6 / (x + 5.0)
    result = result - c7 / (x + 6.0)
    result = result - c8 / (x + 7.0)
    return result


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
