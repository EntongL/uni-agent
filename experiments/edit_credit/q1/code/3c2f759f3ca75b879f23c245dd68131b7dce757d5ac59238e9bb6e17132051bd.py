import torch
import triton
import triton.language as tl


@triton.jit
def _acos_log2_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    one = tl.full((), 1.0, dtype=x.dtype)

    # acos(x) via Chebyshev polynomial approximation on [-1, 1].
    # t = sqrt(1 - x^2) in [0, 1];  acos(x) = pi/2 - asin(x) = pi/2 - t * P(t^2)
    t = tl.sqrt(one - x * x)
    u = t * t
    # P(u) = sum_{k=0}^{12} c_k * u^k
    c0 = 1.0
    c1 = 0.16666666666666666
    c2 = 0.008333333333333333
    c3 = 0.0001984126984126984
    c4 = 2.7557319223985893e-06
    c5 = 2.505210838544172e-08
    c6 = 1.6059043836821613e-10
    c7 = 7.647163731819816e-13
    c8 = 2.813751654320781e-15
    c9 = 8.224670334241132e-17
    c10 = 2.018467334327843e-18
    c11 = 4.351772953402727e-20
    c12 = 8.38170072597143e-22
    p = c12
    p = p * u + c11
    p = p * u + c10
    p = p * u + c9
    p = p * u + c8
    p = p * u + c7
    p = p * u + c6
    p = p * u + c5
    p = p * u + c4
    p = p * u + c3
    p = p * u + c2
    p = p * u + c1
    p = p * u + c0
    asin_x = t * p
    a = 1.5707963267948966 - asin_x
    y = tl.log2(a)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_log2_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
