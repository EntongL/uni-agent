import torch
import triton
import triton.language as tl


@triton.jit
def _rem_and_eq_kernel(dividend_ptr, divisor_ptr, result_ptr, out_ptr, eq_out_ptr,
                       N: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    d = tl.load(dividend_ptr + offs, mask=mask)
    v = tl.load(divisor_ptr + offs, mask=mask)
    q = tl.floor(d / v)
    res = d - q * v
    tl.store(out_ptr + offs, res, mask=mask)

    r = tl.load(result_ptr + offs, mask=mask)
    eq = tl.sum(tl.where(res == r, 1, 0), axis=0)
    if tl.program_id(0) == 0:
        tl.store(eq_out_ptr, eq)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        N = self.dividend.numel()
        dividend = self.dividend.contiguous().view(-1)
        divisor = self.divisor.contiguous().view(-1)
        result = self.result.contiguous().view(-1)
        out = torch.empty(N, dtype=self.dividend.dtype, device=self.dividend.device)
        eq_flat = torch.empty(1, dtype=torch.int32, device=self.dividend.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _rem_and_eq_kernel[grid](dividend, divisor, result, out, eq_flat,
                                 N, BLOCK_SIZE=BLOCK_SIZE)
        x_out = out.view_as(self.dividend)
        equal_result = torch.tensor(bool(eq_flat[0].item()), dtype=torch.bool)
        return x_out, equal_result
