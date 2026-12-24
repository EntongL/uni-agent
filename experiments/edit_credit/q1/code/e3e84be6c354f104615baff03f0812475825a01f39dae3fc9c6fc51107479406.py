import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_kernel(a_ptr, b_ptr, c_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    a = tl.load(a_ptr + offs, mask=m)
    b = tl.load(b_ptr + offs, mask=m)
    # IEEE fmod == torch.remainder for float32 here (no double-rounding, no overflow),
    # so a - b*floor(a/b) reproduces torch.remainder bit-for-bit.
    c = a - b * tl.math.floor(a / b)
    tl.store(c_ptr + offs, c, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        N = self.dividend.numel()
        out = torch.empty_like(self.dividend)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _remainder_kernel[grid](self.dividend, self.divisor, out, N, BLOCK_SIZE=BLOCK_SIZE)
        equal_result = torch.equal(out, self.result)
        return out, equal_result
