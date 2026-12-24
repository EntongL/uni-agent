import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_stack_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    q = tl.math.floor(x / y)
    r = x - q * y
    tl.store(out_ptr + offs, r, mask=mask)
    tl.store(out_ptr + n + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n = x.numel()
        out = torch.empty((2, n), dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _remainder_stack_kernel[grid](x, y, out, n, BLOCK=BLOCK)
        return out
