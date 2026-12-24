import torch
import triton
import triton.language as tl


@triton.jit
def _scale_kernel(x_ptr, out_ptr, dividend, divisor):
    scale = dividend / divisor
    out = tl.load(x_ptr) * scale
    tl.store(out_ptr, out)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.tensor(dividend))
        self.divisor = torch.nn.Parameter(torch.tensor(divisor))

    def forward(self, x):
        out = torch.empty_like(x)
        _scale_kernel[(1,)](x, out, self.dividend, self.divisor)
        return out
