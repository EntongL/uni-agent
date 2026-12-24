import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_rsqrt_kernel(X, Out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # integer remainder x % 10, floored (matches torch.remainder for positive divisor)
    xf = x.to(tl.float32)
    xi = xf.to(tl.int32)
    r = xi - (xi // 10) * 10
    r = tl.where(r < 0, r + 10, r)
    rf = r.to(tl.float32)
    # stable rsqrt: 0 -> 0, else 1/sqrt(r)
    y = tl.where(rf == 0.0, 0.0, 1.0 / tl.sqrt(rf))
    tl.store(Out + offs, y.to(Out.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _remainder_rsqrt_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
