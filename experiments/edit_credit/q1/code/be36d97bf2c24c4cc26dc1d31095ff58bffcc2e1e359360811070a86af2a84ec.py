import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(X, Out, dividend, divisor, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    q = x / dividend
    sign = tl.where(x < 0, -1.0, 1.0)
    q = sign * tl.floor(sign * q)
    r = x - dividend * q
    res = tl.ge(r, divisor)
    tl.store(Out + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super().__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.bool)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _fmod_ge_kernel[grid](x, out, self.dividend, self.divisor, N, BLOCK_SIZE)
        return out
