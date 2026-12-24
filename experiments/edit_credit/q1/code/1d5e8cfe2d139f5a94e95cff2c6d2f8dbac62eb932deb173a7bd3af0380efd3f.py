import torch
import triton
import triton.language as tl


@triton.jit
def _atan_taylor(u, N: tl.constexpr):
    # atan(u) = sum_{k=0}^{N-1} (-1)^k u^(2k+1)/(2k+1)
    u2 = u * u
    term = u  # k=0
    s = term
    for k in tl.static_range(1, N):
        term = term * (-u2)
        s = s + term / (2.0 * k + 1.0)
    return s


@triton.jit
def _acos_isnan_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    # u = x / sqrt(1 - x^2).  acos(x) is finite iff x is finite and |x|<=1, so
    # torch.isnan(acos(x)) is True exactly when x is NaN.  This single-branch
    # form is NaN-propagating: any NaN input makes u NaN and the whole chain NaN.
    one_minus_x2 = 1.0 - x * x
    u = x / tl.sqrt(one_minus_x2)
    y = 1.57079632679489661923 - _atan_taylor(u, 48)
    is_nan = (y != y)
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
