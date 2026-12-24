import torch
import triton
import triton.language as tl


@triton.jit
def _rem_rsqrt_kernel(X, OUT, dividend, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    d = tl.full((), dividend, tl.float32)
    xf = x.to(tl.float32)
    rem = xf - d * tl.floor(xf / d)
    y = tl.rsqrt(rem)
    y = y.to(OUT.dtype.element_ty)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _rem_rsqrt_kernel[grid](x, out, float(self.dividend), n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
