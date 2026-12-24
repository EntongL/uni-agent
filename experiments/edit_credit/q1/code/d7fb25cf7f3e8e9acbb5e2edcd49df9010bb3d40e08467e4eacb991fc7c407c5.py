import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(x_ptr, dividend_ptr, divisor_ptr, out_ptr, n_elements,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    dividend = tl.load(dividend_ptr).to(x.dtype)
    divisor = tl.load(divisor_ptr).to(x.dtype)
    q = tl.math.floor(x / dividend)
    y = x - q * dividend
    result = (y >= divisor).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        dividend_t = torch.tensor(self.dividend, dtype=x.dtype, device=x.device)
        divisor_t = torch.tensor(self.divisor, dtype=x.dtype, device=x.device)
        _fmod_ge_kernel[grid](x, dividend_t, divisor_t, out, n_elements,
                              BLOCK_SIZE=BLOCK_SIZE)
        return out
