import torch
import triton
import triton.language as tl


@triton.jit
def _relu_eq_kernel(x_ptr, y_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    x = tl.maximum(x, 0.0)
    res = (x == y).to(x.dtype)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _relu_eq_kernel[grid](x, y, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
