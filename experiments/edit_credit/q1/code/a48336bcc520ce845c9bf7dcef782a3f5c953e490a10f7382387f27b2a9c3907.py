import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_remainder_kernel(x_ptr, out_ptr, n_elements, divisor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    r = tl.rsqrt(x)
    d = divisor.to(r.dtype)
    rem = r - tl.floor(r / d) * d
    tl.store(out_ptr + offs, rem, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divisor):
        super().__init__()
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _rsqrt_remainder_kernel[grid](x, out, n, self.divisor, BLOCK_SIZE=BLOCK_SIZE)
        return out
