import torch
import triton
import triton.language as tl


@triton.jit
def _stack_add_kernel(x_ptr, t1_ptr, t2_ptr, out_ptr, B, C, BLOCK: tl.constexpr):
    s = tl.program_id(0)
    pid = tl.program_id(1)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < B * C

    if s == 0:
        val = tl.load(x_ptr + off, mask=mask, other=0.0)
    elif s == 1:
        val = tl.load(t1_ptr + off, mask=mask, other=0.0)
    else:
        val = tl.load(t2_ptr + off, mask=mask, other=0.0)

    tl.store(out_ptr + s * B * C + off, val + 1.0, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape, dim):
        super().__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = torch.nn.Parameter(torch.randn(tensor2_shape))
        self.dim = dim

    def forward(self, x):
        B, C = x.shape[1], x.shape[2]
        out = torch.empty((3, B, C), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (3, triton.cdiv(B * C, BLOCK))
        _stack_add_kernel[grid](x, self.tensor1, self.tensor2, out, B, C, BLOCK=BLOCK)
        return out
