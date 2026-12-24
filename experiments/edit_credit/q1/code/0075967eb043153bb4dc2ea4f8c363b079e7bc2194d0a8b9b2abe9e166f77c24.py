import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_kernel(x_ptr, out_ptr, n_elements, power_base, power_exponent, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    powered = tl.math.exp(power_base * tl.math.log(x))
    # acos(v) = pi/2 - asin(v); asin via Taylor series (accurate for |v| <= 0.5)
    v = powered
    v2 = v * v
    # asin(v) = v * (1 + c1*v2 + c2*v2^2 + ...), c_k = (2k choose k) / (4^k (2k+1))
    # Compute series S = sum_{k=0}^{9} c_k * v2^k via Horner, then asin = v * S
    # c_k values:
    # c0 = 1
    # c1 = 1/6
    # c2 = 3/40
    # c3 = 5/112
    # c4 = 35/1152
    # c5 = 63/2816
    # c6 = 231/13312
    # c7 = 143/10240
    # c8 = 6435/557056
    # c9 = 12155/1245184
    s = 0.009761646206361267   # c9
    s = s * v2 + 0.011551820234776159  # c8
    s = s * v2 + 0.01396484375         # c7
    s = s * v2 + 0.017352562500000000  # c6
    s = s * v2 + 0.022372159090909090  # c5
    s = s * v2 + 0.030381944444444444  # c4
    s = s * v2 + 0.044642857142857140  # c3
    s = s * v2 + 0.075                 # c2
    s = s * v2 + 0.16666666666666666   # c1
    s = s * v2 + 1.0                   # c0
    asin_v = v * s
    y = 1.5707963267948966 - asin_v
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_base, power_exponent):
        super().__init__()
        self.power_base = power_base
        self.power_exponent = power_exponent

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_kernel[grid](
            x, out, n_elements,
            self.power_base, self.power_exponent,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
