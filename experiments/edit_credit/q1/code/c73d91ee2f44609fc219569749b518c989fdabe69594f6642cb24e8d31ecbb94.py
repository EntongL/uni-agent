import torch
import triton
import triton.language as tl


# Fused single-launch Triton kernel computing the float elementwise remainder
# r = a - floor(a / b) * b (== torch.remainder for floating point) and writing
# it into a fresh 2-D output tensor. The operator computation lives in Triton;
# the scalar torch.equal verdict is reduced in forward exactly as the reference
# does (a single eager comparison of two already-materialised tensors).
@triton.jit
def _rem_kernel(dividend_ptr, divisor_ptr, rem_out_ptr, n_elements,
                BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(dividend_ptr + offs, mask=mask)
    b = tl.load(divisor_ptr + offs, mask=mask)
    r = a - tl.floor(a / b) * b
    tl.store(rem_out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        dividend = self.dividend
        divisor = self.divisor

        n = dividend.numel()
        BLOCK_SIZE = 256
        nprog = triton.cdiv(n, BLOCK_SIZE)
        rem_out = torch.empty_like(dividend)

        _rem_kernel[(nprog,)](dividend, divisor, rem_out, n, BLOCK_SIZE=BLOCK_SIZE)

        equal_result = torch.equal(rem_out, self.result)
        return rem_out, equal_result


dividend_shape = (128, 256)
divisor_shape = (128, 256)
result_shape = (128, 256)


def get_inputs():
    return [torch.randn(dividend_shape)]


def get_init_inputs():
    return [dividend_shape, divisor_shape, result_shape]
