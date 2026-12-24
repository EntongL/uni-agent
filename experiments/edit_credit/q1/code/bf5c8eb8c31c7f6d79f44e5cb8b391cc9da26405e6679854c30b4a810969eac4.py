import torch
import triton
import triton.language as tl


@triton.jit
def _ge_mul_kernel(x_ptr, out_ptr, threshold, multiplier, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.where(x >= threshold, 1.0, 0.0) * multiplier
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold, multiplier):
        super(ModelNew, self).__init__()
        self.threshold = threshold
        self.multiplier = multiplier

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _ge_mul_kernel[grid](x, out, self.threshold, self.multiplier, n, BLOCK=BLOCK)
        return out
