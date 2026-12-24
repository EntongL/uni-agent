import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_log_kernel(dividend, divisor, out_ptr, BLOCK: tl.constexpr):
    d = tl.load(dividend)
    s = tl.load(divisor)
    result = tl.log(d / s)
    out = tl.full((BLOCK,), result, dtype=tl.float32)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, out)


class ModelNew(nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = nn.Parameter(torch.tensor(dividend))
        self.divisor = nn.Parameter(torch.tensor(divisor))

    def forward(self, x):
        out = torch.empty_like(x)
        _div_log_kernel[(1,)](
            self.dividend,
            self.divisor,
            out,
            BLOCK=x.numel(),
        )
        return out
