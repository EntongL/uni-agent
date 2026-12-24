import torch
import triton
import triton.language as tl


@triton.jit
def _rem_rsqrt_kernel(x_ptr, out_ptr, d_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask)
    d = tl.load(d_ptr).to(tl.float32)
    xd = x.to(tl.float32)
    rem = xd - tl.floor(xd / d) * d
    res = tl.rsqrt(rem)
    tl.store(out_ptr + offs, res.to(x.dtype), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        d = torch.tensor([self.dividend], dtype=torch.float32, device=x.device)
        out = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _rem_rsqrt_kernel[grid](x, out, d, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
