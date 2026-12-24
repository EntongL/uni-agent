import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_log_kernel(dividend, divisor, out, BLOCK: tl.constexpr):
    dv = tl.load(dividend)
    sr = tl.load(divisor)
    result = tl.log(dv / sr)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out + offs, tl.full([BLOCK], result, dtype=out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = nn.Parameter(torch.tensor(dividend))
        self.divisor = nn.Parameter(torch.tensor(divisor))

    def forward(self, x):
        out = torch.empty_like(x)
        BLOCK = 256
        grid = (x.numel() // BLOCK + 1,)
        _div_log_kernel[grid](self.dividend, self.divisor, out, BLOCK=BLOCK)
        return out
