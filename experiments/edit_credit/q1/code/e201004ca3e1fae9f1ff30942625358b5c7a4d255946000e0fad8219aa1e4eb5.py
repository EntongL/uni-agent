import torch
import triton
import triton.language as tl


@triton.jit
def _sin_acos_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.sin(x)
    s = tl.minimum(tl.maximum(s, -1.0), 1.0)
    # acos(s) = 2 * atan(sqrt((1-s)/(1+s)))
    # Handle s near 1: (1-s)/(1+s) -> 0, atan(0)=0, acos=0  (correct)
    # Handle s near -1: (1-s)/(1+s) -> inf, atan(inf)=pi/2, acos=pi (correct)
    one = tl.full([BLOCK], 1.0, dtype=x.dtype)
    ratio = (one - s) / (one + s)
    # For s close to -1, ratio is very large; sqrt is fine
    theta = 2.0 * tl.atan(tl.sqrt(ratio))
    tl.store(out_ptr + offs, theta, mask=mask)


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
