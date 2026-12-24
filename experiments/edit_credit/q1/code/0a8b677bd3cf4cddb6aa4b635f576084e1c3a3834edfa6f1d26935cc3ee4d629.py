import torch
import triton
import triton.language as tl


@triton.jit
def _div_rem_kernel(X, Y, denom, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    d = tl.full((), denom, dtype=x.dtype)
    q = x / d
    r = q - tl.floor(q / 2.0) * 2.0
    tl.store(Y + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, denominator):
        super(ModelNew, self).__init__()
        self.denominator = denominator

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _div_rem_kernel[grid](x, y, self.denominator, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
