import torch
import triton
import triton.language as tl


@triton.jit
def _log2_add_kernel(X, Y, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    LOG2E = 1.4426950408889634
    res = x * LOG2E + y
    tl.store(Out + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        N = x.numel()
        x = x.contiguous()
        y = y.contiguous()
        out = out.contiguous()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _log2_add_kernel[grid](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
