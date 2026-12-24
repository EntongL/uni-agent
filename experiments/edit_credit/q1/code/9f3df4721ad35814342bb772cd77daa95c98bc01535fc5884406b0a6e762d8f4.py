import torch
import triton
import triton.language as tl


@triton.jit
def _div_mul_kernel(x_ptr, dividend_ptr, divisor_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    dividend = tl.load(dividend_ptr)
    divisor = tl.load(divisor_ptr)
    result = (dividend / divisor) * x
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.tensor(dividend))
        self.divisor = torch.nn.Parameter(torch.tensor(divisor))

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _div_mul_kernel[grid](x, self.dividend, self.divisor, out, n, BLOCK=BLOCK)
        return out
