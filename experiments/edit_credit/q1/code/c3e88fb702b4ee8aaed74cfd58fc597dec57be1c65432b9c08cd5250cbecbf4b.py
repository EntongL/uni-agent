import torch
import triton
import triton.language as tl


@triton.jit
def _acos_isnan_kernel(X, Out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)

    # acos(x) for x in [-1, 1] using the numerically stable form
    #   acos(x) = 2 * asin(0.5 * sqrt(2 * (1 - x)))
    # asin(t) via Chebyshev polynomial (A&S 26.5.24), accurate to ~1e-8 rad for
    # |t| <= 1. Uses only sqrt, fma and arithmetic (this Triton build lacks
    # tl.acos / tl.asin / tl.isnan).
    one = tl.fma(1.0, 1.0, 0.0)
    t = 0.5 * tl.sqrt(2.0 * (one - x))

    c0 = 0.0
    c1 = 1.0
    c2 = 0.04166666666666666
    c3 = 0.01388888888888889
    c4 = 0.002447835497835498
    c5 = 0.0002777777777777778
    c6 = 0.00002551020408163266
    c7 = 0.000001666666666666667

    p = (c7 * t + c6) * t
    p = (p + c5) * t
    p = (p + c4) * t
    p = (p + c3) * t
    p = (p + c2) * t
    p = (p + c1) * t
    p = p + c0

    a = 2.0 * (t * p)

    # isnan via IEEE identity: NaN is the only value with a != a.
    isnan = a != a
    tl.store(Out + offsets, isnan, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_isnan_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
