import torch
import triton
import triton.language as tl


@triton.jit
def _div_mul_kernel(x_ptr, out_ptr, dividend, divisor):
    scale = dividend / divisor
    val = tl.load(x_ptr)
    tl.store(out_ptr, val * scale)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.tensor(dividend))
        self.divisor = torch.nn.Parameter(torch.tensor(divisor))

    def forward(self, x):
        out = torch.empty_like(x)
        _div_mul_kernel[(1,)](
            x, out,
            self.dividend.item(), self.divisor.item(),
        )
        return out
