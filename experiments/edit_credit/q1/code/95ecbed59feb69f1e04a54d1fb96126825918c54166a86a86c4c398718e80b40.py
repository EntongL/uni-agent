import torch
import triton
import triton.language as tl


@triton.jit
def _atan_taylor(x, N: tl.constexpr):
    # atan(x) = sum_{k=0}^{N-1} (-1)^k x^(2k+1)/(2k+1), converges for |x|<=1
    x2 = x * x
    term = x  # k=0
    s = term
    for k in tl.static_range(1, N):
        term = term * (-x2)
        s = s + term / (2.0 * k + 1.0)
    return s


@triton.jit
def _atan(x):
    # handle |x| > 1 via atan(x) = pi/2 - atan(1/x)
    ax = tl.abs(x)
    small = ax <= 1.0
    # for the |x|>1 branch, compute atan(1/x)
    r = tl.where(small, x, 1.0 / x)
    a = _atan_taylor(r, 16)
    base = tl.where(small, 0.0, 1.57079632679489661923)
    sign = tl.where(x < 0.0, -1.0, 1.0)
    return sign * (base - a)


@triton.jit
def _acos(x):
    # acos(x) = pi/2 - asin(x); asin(x) = atan(x / sqrt(1 - x^2))
    # clamp to [-1, 1] so sqrt argument is non-negative and result finite;
    # NaN input still yields NaN because comparisons with NaN are False.
    xc = tl.minimum(tl.maximum(x, -1.0), 1.0)
    one_minus_x2 = tl.maximum(1.0 - xc * xc, 0.0)
    t = xc / tl.sqrt(one_minus_x2)
    return 1.57079632679489661923 - _atan(t)


@triton.jit
def _acos_isnan_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    y = _acos(x)
    is_nan = tl.math.isnan(y)
    tl.store(out_ptr + offsets, is_nan, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_isnan_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
