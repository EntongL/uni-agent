import torch
import triton
import triton.language as tl


@triton.jit
def _affine_scalar_kernel(x_ptr, a_ptr, b_ptr, out_ptr):
    ax = tl.load(a_ptr)
    bx = tl.load(b_ptr)
    xv = tl.load(x_ptr)
    res = (xv - ax) * bx
    tl.store(out_ptr, res)


@triton.jit
def _affine_tensor_kernel(x_ptr, a_ptr, b_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    xv = tl.load(x_ptr + offs, mask=mask)
    av = tl.load(a_ptr + offs, mask=mask)
    bv = tl.load(b_ptr + offs, mask=mask)
    res = (xv - av) * bv
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        ax = self.a.item()
        bx = self.b.item()
        out = torch.empty_like(x)
        if x.dim() == 0:
            _affine_scalar_kernel[(1,)](x, self.a, self.b, out)
        else:
            n = x.numel()
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(n, BLOCK_SIZE),)
            _affine_tensor_kernel[grid](x, self.a, self.b, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
