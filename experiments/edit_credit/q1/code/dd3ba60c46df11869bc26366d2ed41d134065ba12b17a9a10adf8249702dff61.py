import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(x_ptr, out_ptr, dividend, divisor, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    d = tl.abs(dividend)
    ax = tl.abs(x)
    ax = ax - d
    rem = tl.maximum(ax, 0.0)
    q = (ax - rem) / d
    f = q - tl.where(rem < 0.0, 1.0, 0.0)
    res = ax - rem - d * f
    neg = (dividend < 0) & (ax >= d)
    res = tl.where(neg, -res, res)
    out = (res >= divisor).to(x.dtype)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _fmod_ge_kernel[grid](x, out, self.dividend, self.divisor, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
