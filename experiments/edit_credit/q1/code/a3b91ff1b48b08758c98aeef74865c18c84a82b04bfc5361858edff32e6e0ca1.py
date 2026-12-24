import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_kernel(
    dividend_ptr,
    divisor_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    a = tl.load(dividend_ptr + offsets, mask=mask)
    b = tl.load(divisor_ptr + offsets, mask=mask)
    q = tl.where(b == 0.0, 0.0, a / b)
    r = a - q * b
    tl.store(out_ptr + offsets, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        dividend = self.dividend
        divisor = self.divisor
        result = self.result
        shape = dividend.shape
        out = torch.empty_like(dividend)
        n_elements = out.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _remainder_kernel[grid](dividend, divisor, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        equal_result = torch.equal(out, result)
        return out, equal_result


dividend_shape = (128, 256)
divisor_shape = (128, 256)
result_shape = (128, 256)


def get_inputs():
    return [torch.randn(dividend_shape)]


def get_init_inputs():
    return [dividend_shape, divisor_shape, result_shape]
