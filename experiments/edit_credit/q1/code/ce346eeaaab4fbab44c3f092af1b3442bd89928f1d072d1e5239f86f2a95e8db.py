import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_fp32_kernel(dividend_ptr, divisor_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # Elementwise IEEE-754 fp32 remainder via truncation:
    # q = trunc(a / b), r = a - b * q. Matches torch.remainder / fmod elementwise.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(dividend_ptr + offs, mask=mask)
    b = tl.load(divisor_ptr + offs, mask=mask)
    q = tl.math.trunc(a / b)
    r = a - b * q
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        n = self.dividend.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        r = torch.empty_like(self.dividend)
        _remainder_fp32_kernel[grid](self.dividend, self.divisor, r, n, BLOCK_SIZE=BLOCK)
        eq = torch.equal(r, self.result)
        return r, eq
