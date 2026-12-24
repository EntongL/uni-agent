import torch
import triton
import triton.language as tl


@triton.jit
def _sub_logical_or_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    diff = x - y
    result = tl.logical_or(diff > 0, diff < 0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, vector_size):
        super().__init__()
        self.vector_size = vector_size

    def forward(self, x, y):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _sub_logical_or_kernel[grid](x, y, out, n, BLOCK=BLOCK)
        return out
