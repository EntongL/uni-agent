import torch
import triton
import triton.language as tl


@triton.jit
def _fuse_log2_add_kernel(X, Y, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x0 = tl.load(X + offs, mask=mask)
    x1 = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    a = tl.log2(x0)
    b = tl.log2(x1)
    t0 = tl.fma(-1.0, a, y)
    t1 = tl.fma(-1.0, b, b)
    res = t0 + t1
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
        _fuse_log2_add_kernel[grid](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
