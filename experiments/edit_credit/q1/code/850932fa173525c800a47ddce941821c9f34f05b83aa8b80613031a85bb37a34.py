import torch
import triton
import triton.language as tl


@triton.jit
def _rem_eq_kernel(dividend_ptr, divisor_ptr, result_ptr, rem_out_ptr,
                   n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(dividend_ptr + offs, mask=mask)
    b = tl.load(divisor_ptr + offs, mask=mask)
    r = a - tl.floor(a / b) * b
    rp = tl.load(result_ptr + offs, mask=mask)
    eq = tl.where(mask, (r == rp).to(tl.int32), 1)
    tl.store(rem_out_ptr + offs, r, mask=mask)
    tl.store(rem_out_ptr + pid, tl.min(eq).to(r.dtype))


def _forward(dividend, divisor, result):
    n = dividend.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    rem_out = torch.empty_like(dividend)
    _rem_eq_kernel[grid](dividend, divisor, result, rem_out,
                         n, BLOCK_SIZE=BLOCK_SIZE)
    return rem_out, bool(rem_out[0].item())


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        return _forward(self.dividend, self.divisor, self.result)


dividend_shape = (128, 256)
divisor_shape = (128, 256)
result_shape = (128, 256)


def get_inputs():
    return [torch.randn(dividend_shape)]


def get_init_inputs():
    return [dividend_shape, divisor_shape, result_shape]
