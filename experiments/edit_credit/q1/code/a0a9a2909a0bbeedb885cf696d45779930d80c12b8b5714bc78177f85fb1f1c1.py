import torch
import triton
import triton.language as tl


@triton.jit
def _affine_kernel(x_ptr, a_val, b_val, out_ptr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    y = (x - a_val) * b_val
    tl.store(out_ptr + offs, y)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        numel = x.numel()
        if numel == 0:
            return out
        a_val = float(self.a.item())
        b_val = float(self.b.item())
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _affine_kernel[grid](x, a_val, b_val, out, BLOCK_SIZE=BLOCK_SIZE)
        return out
