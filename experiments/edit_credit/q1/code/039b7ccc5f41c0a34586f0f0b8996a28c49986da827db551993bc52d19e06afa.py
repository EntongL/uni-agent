import torch
import triton
import triton.language as tl


@triton.jit
def _affine_tile(x_ptr, a_ptr, b_ptr, out_ptr, BLOCK_SIZE: tl.constexpr,
                 total: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask)
    a = tl.load(a_ptr)
    b = tl.load(b_ptr)
    y = (x - a) * b
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        x = x.contiguous()
        a = self.a.reshape(-1).contiguous()
        b = self.b.reshape(-1).contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        if n <= BLOCK_SIZE:
            grid = (1,)
        else:
            grid = (triton.cdiv(n, BLOCK_SIZE),)
        _affine_tile[grid](x, a, b, out, BLOCK_SIZE=BLOCK_SIZE, total=n)
        return out
