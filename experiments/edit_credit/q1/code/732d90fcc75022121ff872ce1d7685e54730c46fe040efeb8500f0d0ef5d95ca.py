import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_kernel(dividend_ptr, divisor_ptr, out_ptr,
                      N: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    d = tl.load(dividend_ptr + offs, mask=mask)
    v = tl.load(divisor_ptr + offs, mask=mask)
    res = tl.where(v != 0.0, d - (d // v) * v, 0.0)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        out = torch.empty_like(self.dividend)
        N = self.dividend.numel()
        dividend = self.dividend.contiguous()
        divisor = self.divisor.contiguous()
        out = out.view(-1)
        dividend = dividend.view(-1)
        divisor = divisor.view(-1)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _remainder_kernel[grid](dividend, divisor, out, N, BLOCK_SIZE=BLOCK_SIZE)
        x_out = out.view_as(self.dividend)
        equal_result = torch.equal(x_out, self.result)
        return x_out, equal_result
