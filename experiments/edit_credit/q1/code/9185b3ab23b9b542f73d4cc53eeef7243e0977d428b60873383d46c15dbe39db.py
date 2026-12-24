import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_rsqrt_kernel(x_ptr, out_ptr, N, dividend, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    xd = x.to(tl.float64)
    xd = xd - tl.floor(xd / dividend) * dividend
    r = tl.rsqrt(xd.to(tl.float32))
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        orig_shape = x.shape
        x = x.reshape(-1)
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _remainder_rsqrt_kernel[grid](x, out, N, self.dividend, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
