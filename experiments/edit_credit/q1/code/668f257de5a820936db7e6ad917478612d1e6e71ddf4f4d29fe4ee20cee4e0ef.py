import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_cumsum_kernel(X, Out, divisor, offset, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    v = tl.fmod(x, divisor)
    result = tl.cumsum(v, axis=0) + offset
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, offset):
        super().__init__()
        self.divisor = divisor
        self.offset = offset

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        block = 128
        grid = (1,)
        _fmod_cumsum_kernel[grid](x, out, self.divisor, self.offset, n, BLOCK=block)
        return out
