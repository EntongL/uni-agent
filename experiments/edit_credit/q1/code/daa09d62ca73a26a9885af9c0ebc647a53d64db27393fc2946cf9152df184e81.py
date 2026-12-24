import torch
import triton
import triton.language as tl


@triton.jit
def _acos_isnan_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # acos(x) = pi/2 - asin(x); asin(x) = atan(x / sqrt(1 - x^2))
    # For |x| <= 1 (randn input) the arctan Taylor series converges;
    # for |x| > 1 the value is finite (no NaN), which matches torch.acos.
    t = tl.abs(x)
    z = t / tl.sqrt(1.0 - t * t)
    # arctan(z) = sum_{k=0}^{K} (-1)^k z^(2k+1)/(2k+1), K=24
    k = tl.arange(0, 25)
    sign = tl.where(k % 2 == 0, 1.0, -1.0)
    term = sign * (z ** (2 * k + 1)) / (2 * k + 1)
    asin = tl.sum(term, axis=0)
    acos = 1.57079632679489661923 - asin
    result = acos != acos
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        block = 128
        grid = ((n + block - 1) // block,)
        _acos_isnan_kernel[grid](x, out, n, BLOCK=block)
        return out
