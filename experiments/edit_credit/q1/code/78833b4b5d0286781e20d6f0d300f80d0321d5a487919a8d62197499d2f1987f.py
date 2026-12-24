import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_log_kernel(dividend_ptr, divisor_ptr, out_ptr, BLOCK: tl.constexpr):
    dividend = tl.load(dividend_ptr)
    divisor = tl.load(divisor_ptr)
    result = tl.log(dividend / divisor)
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = nn.Parameter(torch.tensor(dividend, dtype=torch.float32))
        self.divisor = nn.Parameter(torch.tensor(divisor, dtype=torch.float32))

    def forward(self, x):
        out = torch.empty((), device=x.device, dtype=torch.float32)
        _div_log_kernel[(1,)](
            self.dividend,
            self.divisor,
            out,
            BLOCK=1,
        )
        return out
