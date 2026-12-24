import torch
import triton
import triton.language as tl


@triton.jit
def _scale_kernel(x_ptr, dividend_ptr, divisor_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    dividend = tl.load(dividend_ptr)
    divisor = tl.load(divisor_ptr)
    scale = dividend / divisor
    x = tl.load(x_ptr + off, mask=mask)
    tl.store(out_ptr + off, x * scale, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.tensor(dividend))
        self.divisor = torch.nn.Parameter(torch.tensor(divisor))

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (1,)
        _scale_kernel[grid](x, self.dividend, self.divisor, out, n, BLOCK=128)
        return out
