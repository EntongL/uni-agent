import torch
import triton
import triton.language as tl


@triton.jit
def _affine_kernel(X, A, B, Y, BLOCK_SIZE: tl.constexpr):
    x = tl.load(X)
    a = tl.load(A)
    b = tl.load(B)
    y = (x - a) * b
    tl.store(Y, y)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        y = torch.empty_like(x)
        _affine_kernel[(1,)](x, self.a, self.b, y, BLOCK_SIZE=1)
        return y
