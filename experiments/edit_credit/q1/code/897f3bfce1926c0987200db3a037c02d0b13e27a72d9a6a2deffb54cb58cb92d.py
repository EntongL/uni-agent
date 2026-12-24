import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_log_kernel(dividend, divisor, out_ptr, BLOCK: tl.constexpr):
    d = tl.load(dividend)
    s = tl.load(divisor)
    val = tl.log(d / s)
    tl.store(out_ptr, val)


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
