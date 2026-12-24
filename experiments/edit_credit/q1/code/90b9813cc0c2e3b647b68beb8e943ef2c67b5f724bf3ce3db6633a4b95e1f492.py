import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_log_kernel(dividend, divisor, out):
    d = tl.load(dividend)
    s = tl.load(divisor)
    tl.store(out, tl.log(d / s))


class ModelNew(nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = nn.Parameter(torch.tensor(dividend))
        self.divisor = nn.Parameter(torch.tensor(divisor))

    def forward(self, x):
        out = torch.empty((), dtype=self.dividend.dtype, device=self.dividend.device)
        _div_log_kernel[(1,)](self.dividend, self.divisor, out)
        return out
