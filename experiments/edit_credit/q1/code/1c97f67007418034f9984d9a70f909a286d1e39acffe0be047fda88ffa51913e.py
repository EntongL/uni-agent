import torch
import triton
import triton.language as tl


@triton.jit
def _affine_scalar_kernel(X, A, B, Y):
    """Scalar affine transform: y = (x - a) * b, all scalars."""
    x = tl.load(X)
    a = tl.load(A)
    b = tl.load(B)
    y = (x - a) * b
    tl.store(Y, y)


@triton.jit
def _affine_vec_kernel(X, A, B, Y, N, BLOCK_SIZE: tl.constexpr):
    """Elementwise affine transform: y[i] = (x[i] - a) * b."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(A)
    b = tl.load(B)
    x = tl.load(X + offs, mask=mask)
    y = (x - a) * b
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        numel = x.numel()
        if numel == 1:
            _affine_scalar_kernel[(1,)](x, self.a, self.b, y)
        else:
            BLOCK_SIZE = 256
            grid = (triton.cdiv(numel, BLOCK_SIZE),)
            _affine_vec_kernel[grid](x, self.a, self.b, y, numel, BLOCK_SIZE=BLOCK_SIZE)
        return y
