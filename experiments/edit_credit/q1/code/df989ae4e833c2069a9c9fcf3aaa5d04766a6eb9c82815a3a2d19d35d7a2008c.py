import torch
import triton
import triton.language as tl


@triton.jit
def _log2_mul_kernel(x_ptr, out_ptr, multiplier, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.log2(x) * multiplier
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _log2_mul_kernel[grid](x, out, self.multiplier, n, BLOCK=BLOCK)
        return out
