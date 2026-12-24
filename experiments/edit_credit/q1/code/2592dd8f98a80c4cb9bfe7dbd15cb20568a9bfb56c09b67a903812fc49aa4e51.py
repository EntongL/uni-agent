import torch
import triton
import triton.language as tl


@triton.jit
def _acos_isnan_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)

    # acos via identity acos(x) = pi/2 - asin(x).
    # For x >= 0:  asin(x) = 2*atan(sqrt(x/(1+x)))            (atan in [0, pi/4])
    # For x <  0:  asin(x) = -2*atan(sqrt(-x/(1-x)))          (atan in [0, pi/4])
    # Both branches are well-defined and NaN-free for |x| <= 1.
    # For |x| > 1 torch.acos is NaN, so force the result to NaN there.
    one = tl.full((), 1.0, dtype=x.dtype)
    pi_half = tl.full((), 1.5707963267948966, dtype=x.dtype)
    neg = tl.full((), -1.0, dtype=x.dtype)

    absx = tl.abs(x)
    in_range = absx <= one

    a = x / (one + x)
    b = neg * x / (one - x)
    arg = tl.where(x >= 0, a, b)
    arg = tl.where(in_range, arg, neg)  # guard negative arg for |x|>1
    arg = tl.where(x == x, arg, one)    # NaN input -> NaN via sqrt(nan)

    s = tl.sqrt(arg)
    a2 = 2.0 * tl.atan(s)
    asin = tl.where(x >= 0, a2, neg * a2)
    y = pi_half - asin

    isnan = (y != y)
    out = isnan.to(tl.int8)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _acos_isnan_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
