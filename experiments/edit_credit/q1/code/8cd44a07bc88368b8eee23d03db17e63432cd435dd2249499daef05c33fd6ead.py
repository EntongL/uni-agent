import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_remainder_kernel(X, Y, DIVIDEND, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    d = tl.full((), DIVIDEND, dtype=x.dtype)
    # torch.remainder(x, d) == fmodf(x, d) for positive divisor d
    q = tl.floor(x / d)
    r = x - d * q
    # torch.rsqrt(r)
    inv = tl.rsqrt(r)
    tl.store(Y + offs, inv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.reshape(-1)
        n = x2.numel()
        out = torch.empty_like(x2)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _rsqrt_remainder_kernel[grid](x2, out, float(self.dividend), n, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
