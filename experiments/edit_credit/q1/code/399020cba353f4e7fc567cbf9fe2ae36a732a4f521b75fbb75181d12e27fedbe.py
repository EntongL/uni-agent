import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(X, Out, N, dividend, divisor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # fmod: x - floor(x / dividend) * dividend
    q = tl.floor(x / dividend)
    fmod = x - q * dividend
    ge = fmod >= divisor
    tl.store(Out + offs, ge, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _fmod_ge_kernel[grid](x, out, N, self.dividend, self.divisor, BLOCK_SIZE)
        return out
