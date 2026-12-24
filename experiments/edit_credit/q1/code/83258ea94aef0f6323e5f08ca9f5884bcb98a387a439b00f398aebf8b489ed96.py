import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_kernel(a_ptr, b_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    q = tl.where(b == 0, 0.0, tl.floor(a / b))
    r = a - q * b
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        a = self.dividend
        b = self.divisor
        out = torch.empty_like(a)
        N = a.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _remainder_kernel[grid](a, b, out, N, BLOCK_SIZE=BLOCK_SIZE)
        equal_result = torch.equal(out, self.result)
        return out, equal_result


dividend_shape = (128, 256)
divisor_shape = (128, 256)
result_shape = (128, 256)


def get_inputs():
    return [torch.randn(dividend_shape)]


def get_init_inputs():
    return [dividend_shape, divisor_shape, result_shape]
