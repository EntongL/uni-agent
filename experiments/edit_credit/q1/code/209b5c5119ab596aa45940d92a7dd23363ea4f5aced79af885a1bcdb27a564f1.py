import torch
import triton
import triton.language as tl


@triton.jit
def _rem_rsqrt_kernel(x_ptr, out_ptr, n_elements,
                      DIVIDEND,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    xf = x.to(tl.float32)

    # IEEE 754 floor-div remainder: matches torch.remainder semantics
    q = tl.floor_div(xf, DIVIDEND)
    r = xf - q * DIVIDEND
    r = tl.maximum(r, 0.0)

    # rsqrt with safe handling of 0 -> inf (torch.rsqrt(0) = inf)
    out = tl.math.rsqrt(r)
    out = tl.where(r == 0.0, tl.full((), float("inf"), tl.float32), out)

    tl.store(out_ptr + offsets, out.to(x.dtype), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        x = x.contiguous()
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _rem_rsqrt_kernel[grid](
            x, out, n,
            float(self.dividend),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
