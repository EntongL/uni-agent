import torch
import triton
import triton.language as tl


@triton.jit
def _affine_inplace_kernel(X, A, B, N, BLOCK_SIZE: tl.constexpr):
    """Affine transform y = (x - a) * b, written in place to X."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(A)
    b = tl.load(B)
    x = tl.load(X + offs, mask=mask)
    y = (x - a) * b
    tl.store(X + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        BLOCK_SIZE = 1
        if numel <= 1024:
            BLOCK_SIZE = 1
        elif numel <= 4096:
            BLOCK_SIZE = 16
        else:
            BLOCK_SIZE = 128
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _affine_inplace_kernel[grid](x, self.a, self.b, numel, BLOCK_SIZE=BLOCK_SIZE)
        return x
