import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_log_kernel(dividend, divisor, out, BLOCK: tl.constexpr):
    d = tl.load(dividend).to(tl.float32)
    s = tl.load(divisor).to(tl.float32)
    val = tl.log(d / s)
    tl.store(out, val)


class ModelNew(nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = nn.Parameter(torch.tensor(dividend, dtype=torch.float32))
        self.divisor = nn.Parameter(torch.tensor(divisor, dtype=torch.float32))

    def forward(self, x):
        out = torch.empty((), device=x.device, dtype=torch.float32)
        _div_log_kernel[(1,)](self.dividend, self.divisor, out, BLOCK=1)
        return out
