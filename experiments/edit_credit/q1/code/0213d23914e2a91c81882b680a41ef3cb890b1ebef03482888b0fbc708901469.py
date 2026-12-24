import torch
import triton
import triton.language as tl


@triton.jit
def _rem_rsqrt_kernel(x_ptr, y_ptr, n_elements, dividend, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # torch.remainder(x, d) = x - d * floor(x / d)
    r = x - dividend * tl.math.floor(x / dividend)
    res = tl.rsqrt(r)
    tl.store(y_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        dividend = float(self.dividend)
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _rem_rsqrt_kernel[grid](x, y, n_elements, dividend, BLOCK_SIZE=BLOCK_SIZE)
        return y
