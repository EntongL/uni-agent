import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_rsqrt_kernel(x_ptr, out_ptr, n_elements, dividend, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    xd = x.to(tl.float64)
    dv = tl.full((), dividend, tl.float64)
    rem = xd - dv * tl.floor(xd / dv)
    rem = rem.to(x_ptr.dtype.element_ty)
    y = tl.math.rsqrt(rem)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _remainder_rsqrt_kernel[grid](x, out, n, self.dividend, BLOCK_SIZE=BLOCK_SIZE)
        return out
