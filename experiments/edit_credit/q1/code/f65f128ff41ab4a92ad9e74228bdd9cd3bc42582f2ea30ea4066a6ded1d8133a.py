import torch
import triton
import triton.language as tl


@triton.jit
def _affine_kernel(x_ptr, out_ptr, a_ptr, b_ptr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    a = tl.load(a_ptr)
    b = tl.load(b_ptr)
    y = (x - a) * b
    tl.store(out_ptr + offs, y)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        # store as 1-element 1D tensors so tl.load(ptr) works reliably
        if isinstance(a, torch.Tensor):
            self.a = a.reshape(1).contiguous()
        else:
            self.a = torch.tensor([float(a)])
        if isinstance(b, torch.Tensor):
            self.b = b.reshape(1).contiguous()
        else:
            self.b = torch.tensor([float(b)])

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _affine_kernel[grid](x, out, self.a, self.b, BLOCK_SIZE=BLOCK_SIZE)
        return out
