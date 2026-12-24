import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_log_kernel(dividend, divisor, out, BLOCK: tl.constexpr):
    d = tl.load(dividend)
    s = tl.load(divisor)
    x = d / s
    y = tl.log(x)
    tl.store(out, y)


class ModelNew(nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = nn.Parameter(torch.tensor(dividend))
        self.divisor = nn.Parameter(torch.tensor(divisor))

    def forward(self, x):
        out = torch.empty((), device=self.dividend.device, dtype=torch.float32)
        _div_log_kernel[(1,)](
            self.dividend,
            self.divisor,
            out,
            BLOCK=1,
        )
        return out
