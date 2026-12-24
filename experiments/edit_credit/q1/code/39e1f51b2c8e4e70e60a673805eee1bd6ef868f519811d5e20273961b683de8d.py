import torch
import triton
import triton.language as tl


@triton.jit
def _div_mul_kernel(x_ptr, out_ptr, dividend, divisor, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < 1
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    scale = dividend / divisor
    tl.store(out_ptr + offs, scale * x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.tensor(dividend))
        self.divisor = torch.nn.Parameter(torch.tensor(divisor))

    def forward(self, x):
        out = torch.empty_like(x)
        grid = (1,)
        _div_mul_kernel[grid](
            x, out, self.dividend, self.divisor, BLOCK=1,
        )
        return out
