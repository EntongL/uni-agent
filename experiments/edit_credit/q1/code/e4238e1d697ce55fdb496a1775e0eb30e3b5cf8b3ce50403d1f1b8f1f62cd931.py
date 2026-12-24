import torch
import triton
import triton.language as tl


@triton.jit
def _affine_scalar_kernel(X, A, B, OUT):
    x = tl.load(X)
    a = tl.load(A)
    b = tl.load(B)
    y = (x - a) * b
    tl.store(OUT, y)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        x = torch.as_tensor(x)
        if not x.is_floating_point():
            x = x.to(torch.float32)
        x = x.contiguous()
        a = torch.as_tensor(self.a)
        if not a.is_floating_point():
            a = a.to(torch.float32)
        b = torch.as_tensor(self.b)
        if not b.is_floating_point():
            b = b.to(torch.float32)
        a = a.contiguous()
        b = b.contiguous()
        out = torch.empty_like(x)
        _affine_scalar_kernel[(1,)](x, a, b, out)
        return out
