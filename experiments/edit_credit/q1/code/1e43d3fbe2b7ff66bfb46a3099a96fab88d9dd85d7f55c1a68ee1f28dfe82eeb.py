import torch
import triton
import triton.language as tl


@triton.jit
def _acos_maximum_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # acos(x) = pi/2 - asin(x); asin(x) = x * sum_{k>=0} c_k * x^(2k)
    # c_k = (2k)! / (4^k (k!)^2 (2k+1)); c_0 = 1, c_{k+1} = c_k * (2k+1)/(2k+2)
    x2 = x * x
    s = tl.zeros([BLOCK_SIZE], dtype=x.dtype)
    c = tl.zeros([BLOCK_SIZE], dtype=x.dtype)
    for k in range(0, 18):
        c = c * (2.0 * k + 1.0) / (2.0 * k + 2.0)
        s = s * x2 + c
    asin_x = x * s
    y = 1.5707963267948966 - asin_x
    # Near x -> 1 the series loses precision; use acos(x) ~= sqrt(2(1-x))
    # (relative error ~ (1-x)/12) for x > 0.98.
    small = tl.sqrt(tl.maximum(2.0 * (1.0 - x), 0.0))
    y = tl.where(x > 0.98, small, y)
    y = tl.maximum(y, tl.zeros([BLOCK_SIZE], dtype=y.dtype))
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_maximum_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
