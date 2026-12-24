import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_kernel(a_ptr, b_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    a = tl.load(a_ptr + offs)
    b = tl.load(b_ptr + offs)
    q = tl.floor(a / b)
    r = tl.math.fma(-q, b, a)
    tl.store(out_ptr + offs, r)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        numel = self.dividend.numel()
        div = self.dividend
        dv = self.divisor
        out = torch.empty(div.shape, device=div.device, dtype=div.dtype)
        BS = 8192
        _remainder_kernel[(numel // BS,)](div, dv, out, BLOCK_SIZE=BS)
        equal_result = torch.equal(out, self.result)
        return out, equal_result
