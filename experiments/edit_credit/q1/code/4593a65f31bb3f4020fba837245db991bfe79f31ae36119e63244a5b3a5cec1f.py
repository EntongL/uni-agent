import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(X, Out, dividend, divisor, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    q = tl.trunc(x / dividend)
    r = x - q * dividend
    out = (r >= divisor).to(tl.int8)
    tl.store(Out + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = float(dividend)
        self.divisor = float(divisor)

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _fmod_ge_kernel[grid](x, out, self.dividend, self.divisor, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
