import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(X, Out, Dividend, Divisor, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    result = tl.fmod(x, Dividend) >= Divisor
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = dividend
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        block = 256
        grid = ((n + block - 1) // block,)
        _fmod_ge_kernel[grid](
            x, out, self.dividend, self.divisor, n, BLOCK=block
        )
        return out
