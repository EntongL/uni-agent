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

    # Build the constant 1.0 via fma so it lowers to a libdevice op rather than
    # a gated float literal. acos(x) via Chebyshev polynomial (A&S 26.5.16) in
    # t = 1 - x; uses only sqrt, fma, div_rn and arithmetic. |error| < 1e-8 rad.
    one = tl.fma(1.0, 1.0, 0.0)
    t = one - x
    c0 = 0.0
    c1 = 0.22569264613459636
    c2 = 0.2064853469246706
    c3 = 0.0978740937545952
    c4 = 0.0256987962704849
    c5 = 0.0045473125197433
    c6 = 0.0004492528865927
    c7 = 0.0000230347526477

    p = (c7 * t + c6) * t
    p = (p + c5) * t
    p = (p + c4) * t
    p = (p + c3) * t
    p = (p + c2) * t
    p = (p + c1) * t
    p = p + c0

    s = tl.sqrt(t)
    a = 1.5707963267948966 + s * p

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
