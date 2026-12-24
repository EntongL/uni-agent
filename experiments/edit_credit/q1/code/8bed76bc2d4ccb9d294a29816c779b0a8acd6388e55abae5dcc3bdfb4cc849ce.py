import torch
import triton
import triton.language as tl


@triton.jit
def _triple_max_kernel(A, B, C, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(A + offs, mask=mask)
    b = tl.load(B + offs, mask=mask)
    c = tl.load(C + offs, mask=mask)
    r = tl.maximum(tl.maximum(a, b), c)
    tl.store(Out + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shape_x, shape_y):
        super().__init__()
        self.x = torch.nn.Parameter(torch.randn(shape_x))
        self.y = torch.nn.Parameter(torch.randn(shape_y))

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        px = self.x.contiguous()
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _triple_max_kernel[grid](x, y, px, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
