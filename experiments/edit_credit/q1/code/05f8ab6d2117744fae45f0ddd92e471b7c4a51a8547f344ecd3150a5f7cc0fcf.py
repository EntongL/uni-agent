import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos(x):
    # Maclaurin series of acos(x) about x=0, converges for all x in [0,1].
    # term_k = ( (2k-1)!! / (2k)!! ) * x^(2k-1) / (2k-1)
    n = x.to(tl.float64)
    t = n
    s = 1.5707963267948966192313216916397514420986  # pi/2
    s = s - t
    for k in range(1, 128):
        kf = k.to(tl.float64)
        t = t * (2.0 * kf - 1.0) / (2.0 * kf) * n * n
        s = s - t / (2.0 * kf - 1.0)
    return s.to(tl.float32)


@triton.jit
def _pow_acos_kernel(x_ptr, out_ptr, n_elements, power_base, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.exp(power_base * tl.log(x))
    y = _acos(y)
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
        grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _pow_acos_kernel[grid](x, out, n_elements, self.power_base, BLOCK_SIZE=BLOCK_SIZE)
        return out
