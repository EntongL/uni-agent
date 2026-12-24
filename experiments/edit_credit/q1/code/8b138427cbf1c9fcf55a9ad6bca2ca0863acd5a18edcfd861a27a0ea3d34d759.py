import torch
import triton
import triton.language as tl


@triton.jit
def _affine_scalar_kernel(x_ptr, a_ptr, b_ptr, y_ptr):
    x = tl.load(x_ptr)
    a = tl.load(a_ptr)
    b = tl.load(b_ptr)
    y = (x - a) * b
    tl.store(y_ptr, y)


@triton.jit
def _affine_vec_kernel(x_ptr, a_ptr, b_ptr, y_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(a_ptr)
    b = tl.load(b_ptr)
    x = tl.load(x_ptr + offs, mask=mask)
    y = (x - a) * b
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        a = self.a
        b = self.b
        if x.dim() == 0:
            x = x.reshape(1)
            out = torch.empty_like(x)
            _affine_scalar_kernel[(1,)](x, a, b, out)
            return out.reshape(())
        flat = x.reshape(-1)
        out = torch.empty_like(flat)
        N = flat.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _affine_vec_kernel[grid](flat, a, b, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x.shape)
