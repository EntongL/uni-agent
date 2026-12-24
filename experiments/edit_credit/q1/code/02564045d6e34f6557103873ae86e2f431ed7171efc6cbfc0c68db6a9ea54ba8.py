import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(X, Y, N, dividend, divisor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(X + offsets, mask=mask)
    # IEEE-754 fmod (matches torch.fmod): x - trunc(x / d) * d
    # Emulate trunc() with a sign-aware integer cast (correct for negative x).
    t = x / dividend
    sign = tl.where(t < 0, -1.0, 1.0)
    q = sign * (tl.abs(t).to(tl.int32)).to(tl.float32)
    r = x - q * dividend
    out = r >= divisor
    tl.store(Y + offsets, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _fmod_ge_kernel[grid](x, y, n, self.dividend, self.divisor, BLOCK_SIZE=BLOCK_SIZE)
        return y
