import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_rsqrt_kernel(
    x_ptr,
    out_ptr,
    dividend,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    xd = x.to(tl.float64)
    d = tl.full((1,), dividend, tl.float64)
    # remainder = fmod(x, d) == x - d * floor(x / d) for d > 0.
    rem = xd - d * tl.floor(xd / d)
    r = tl.rsqrt(rem)
    tl.store(out_ptr + offsets, r.to(tl.float32), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = float(dividend)
        self.divisor = float(divisor)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _remainder_rsqrt_kernel[grid](x, out, self.dividend, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
