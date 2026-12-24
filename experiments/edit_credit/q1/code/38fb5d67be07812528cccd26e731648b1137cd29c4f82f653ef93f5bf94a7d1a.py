import torch
import triton
import triton.language as tl


@triton.jit
def _rem_rsqrt_kernel(x_ptr, out_ptr, n_elem, dividend, divisor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask)

    dv = dividend.to(x.dtype)
    ds = divisor.to(x.dtype)

    # torch.remainder(x, dividend) = C fmod semantics (sign follows dividend, which is +int here)
    q = tl.floor(x / dv)
    r = x - q * dv

    # torch.rsqrt(r) = 1 / sqrt(r)
    rr = tl.maximum(r, 1e-30)
    y = tl.exp2(-0.5 * tl.log2(rr))

    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _rem_rsqrt_kernel[grid](x, out, n, self.dividend, self.divisor, BLOCK_SIZE=BLOCK_SIZE)
        return out
