import torch
import triton
import triton.language as tl


@triton.jit
def _ge_mul_kernel(x_ptr, out_ptr, threshold, multiplier, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    ge = x >= threshold
    res = tl.where(ge, multiplier, 0.0)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold, multiplier):
        super(ModelNew, self).__init__()
        self.threshold = threshold
        self.multiplier = multiplier

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _ge_mul_kernel[grid](x, out, self.threshold, self.multiplier, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
