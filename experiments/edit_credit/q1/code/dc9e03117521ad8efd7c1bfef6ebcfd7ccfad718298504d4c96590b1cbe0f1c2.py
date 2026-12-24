import torch
import triton
import triton.language as tl


@triton.jit
def _sin_acos_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # acos(sin(x)) = |r| where r = x - pi/2, folded into [-pi, pi]
    # r = x - pi/2
    # fold: r_mod = r - 2*pi*floor(r/(2*pi) + 0.5)  (round to nearest multiple of 2*pi)
    # result = |r_mod|, which is in [0, pi]
    pi = 3.141592653589793
    two_pi = 6.283185307179586
    r = x - 1.5707963267948966
    # round(r / two_pi) = floor(r / two_pi + 0.5)
    k = tl.floor(r / two_pi + 0.5)
    r_mod = r - k * two_pi
    # r_mod is in [-pi, pi], result is |r_mod|
    result = tl.abs(r_mod)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _sin_acos_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
