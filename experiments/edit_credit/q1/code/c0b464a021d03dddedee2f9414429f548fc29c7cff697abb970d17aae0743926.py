import torch
import triton
import triton.language as tl


@triton.jit
def _softplus_probe_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask)
    r = tl.log(1.0 + tl.exp(v))
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _softplus_probe_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
