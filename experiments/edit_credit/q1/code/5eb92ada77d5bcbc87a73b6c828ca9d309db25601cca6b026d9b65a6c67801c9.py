import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_kernel(r_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    r = tl.load(r_ptr + offs, mask=mask)
    sign = tl.sign(r)
    absr = tl.abs(r)
    # initial estimate for 1/sqrt(absr); refine with Newton-Raphson
    inv = tl.rsqrt(absr)
    for _ in tl.static_range(3):
        inv = inv * (1.5 - 0.5 * (absr * inv * inv))
    y = sign * inv
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend

    def forward(self, x):
        d = self.dividend
        q = torch.floor_divide(x, d)
        r = torch.remainder(x, q * d)
        out = torch.empty_like(r, dtype=torch.float32)
        n = r.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _rsqrt_kernel[grid](r, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
