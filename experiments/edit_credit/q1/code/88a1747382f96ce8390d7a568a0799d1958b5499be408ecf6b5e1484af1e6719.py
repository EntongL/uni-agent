import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_remainder_kernel(x_ptr, out_ptr, n, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    r = tl.rsqrt(x)
    q = r / divisor
    # trunc toward zero
    tq = tl.where(q >= 0, tl.floor(q), -tl.floor(-q))
    y = r - divisor * tq
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divisor):
        super().__init__()
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (1,)
        _rsqrt_remainder_kernel[grid](x, out, n, self.divisor, BLOCK=4096)
        return out
