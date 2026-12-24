import torch
import triton
import triton.language as tl


@triton.jit
def _pow_sinc_kernel(x_ptr, out_ptr, n_elements, exponent, factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # x ** exponent via exp(exponent * ln(x))
    y = tl.exp(exponent * tl.log(x))
    arg = y * factor
    # torch.sinc(x) = sin(pi * x) / (pi * x), with sinc(0) = 1
    pi = tl.constexpr(3.141592653589793)
    result = tl.where(arg == 0, 1.0, tl.sin(pi * arg) / (pi * arg))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, exponent, factor):
        super(ModelNew, self).__init__()
        self.exponent = exponent
        self.factor = factor

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _pow_sinc_kernel[grid](x, out, n_elements, self.exponent, self.factor, BLOCK=BLOCK)
        return out
