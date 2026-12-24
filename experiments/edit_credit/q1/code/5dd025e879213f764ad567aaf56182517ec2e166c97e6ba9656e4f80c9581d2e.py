import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_acos_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    x = tl.log2(x)

    # acos(x) = pi/2 - asin(x), x in [-1, 1]
    # asin(x) = sign(x) * (x + x^3 * (a1 + x^2 * (a2 + x^2 * (a3 + x^2 * (a4 + x^2 * (a5 + x^2 * (a6 + x^2 * (a7 + x^2 * (a8 + x^2 * (a9 + x^2 * a10))))))))))
    # coefficients for asin(x) polynomial (Chebyshev-like fit on [0,1])
    # Use Taylor series of asin(x) = sum_{n=0}^inf C(n) x^(2n+1), C(n) = (2n)!/(4^n (n!)^2 (2n+1))
    # C(0)=1, C(1)=1/6, C(2)=3/40, C(3)=5/112, C(4)=35/1152, C(5)=63/2816, C(6)=231/13312, C(7)=143/10240, C(8)=6435/491520, C(9)=12155/1032192
    x2 = x * x
    # Horner from highest degree
    p = 12155.0 / 1032192.0
    p = p * x2 + 6435.0 / 491520.0
    p = p * x2 + 143.0 / 10240.0
    p = p * x2 + 231.0 / 13312.0
    p = p * x2 + 63.0 / 2816.0
    p = p * x2 + 35.0 / 1152.0
    p = p * x2 + 5.0 / 112.0
    p = p * x2 + 3.0 / 40.0
    p = p * x2 + 1.0 / 6.0
    asin_x = x * (1.0 + x2 * p)
    acos_x = 1.57079632679489661923 - asin_x
    tl.store(Y + offsets, acos_x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log2_acos_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
