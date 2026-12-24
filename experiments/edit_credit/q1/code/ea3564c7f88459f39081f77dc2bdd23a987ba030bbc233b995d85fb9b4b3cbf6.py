import torch
import triton
import triton.language as tl


@triton.jit
def _div_scalar_kernel(dividend, divisor, x, out, N, BLOCK: tl.constexpr):
    scale = tl.load(dividend) / tl.load(divisor)
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x + offs, mask=mask)
    tl.store(out + offs, vals * scale, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.tensor(dividend))
        self.divisor = torch.nn.Parameter(torch.tensor(divisor))

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (256,)
        _div_scalar_kernel[grid](
            self.dividend, self.divisor, x, out, n, BLOCK=BLOCK,
        )
        return out
