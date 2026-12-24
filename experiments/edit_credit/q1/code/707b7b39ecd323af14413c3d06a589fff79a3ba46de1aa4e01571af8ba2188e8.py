import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_remainder_kernel(x_ptr, out_ptr, dividend, divisor, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)

    # Compute torch.remainder(x, dividend) elementwise
    # torch.remainder(r, d) = r - d * floor(r / d)
    r = dividend
    d = divisor
    flr = tl.floor(x / d)
    remainder = x - d * flr

    # Compute rsqrt of the remainder
    result = tl.rsqrt(remainder)

    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _rsqrt_remainder_kernel[grid](
            x, out, self.dividend, self.divisor, n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
