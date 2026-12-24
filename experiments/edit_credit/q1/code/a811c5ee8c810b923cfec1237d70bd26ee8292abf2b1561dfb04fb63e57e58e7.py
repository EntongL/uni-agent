import torch
import triton
import triton.language as tl


@triton.jit
def _div_scale_kernel(x_ptr, out_ptr, dividend, divisor, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    scale = dividend / divisor
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x * scale, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.tensor(dividend))
        self.divisor = torch.nn.Parameter(torch.tensor(divisor))

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (1,)
        _div_scale_kernel[grid](
            x, out,
            float(self.dividend), float(self.divisor),
            n, BLOCK=128,
        )
        return out
