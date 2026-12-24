import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_remainder_kernel(X, Out, divisor, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    r = tl.rsqrt(x)
    d = divisor.to(tl.float32)
    # IEEE-754 remainder: fmod(r, d), sign follows the dividend
    q = tl.floor(r / d)
    res = r - q * d
    tl.store(Out + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divisor):
        super().__init__()
        self.input_size = input_size
        self.divisor = float(divisor)

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _rsqrt_remainder_kernel[grid](x_flat, out_flat, self.divisor, N,
                                      BLOCK_SIZE=BLOCK_SIZE)
        return out
