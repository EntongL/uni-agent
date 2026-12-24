import torch
import triton
import triton.language as tl


@triton.jit
def _ge_mul_kernel(x_ptr, out_ptr, n_elements, threshold, multiplier, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    ge = x >= threshold
    out = tl.where(ge, multiplier, 0.0)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold, multiplier):
        super().__init__()
        self.threshold = threshold
        self.multiplier = multiplier

    def forward(self, x):
        threshold = float(self.threshold)
        multiplier = float(self.multiplier)
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _ge_mul_kernel[grid](x, out, n, threshold, multiplier, BLOCK_SIZE=BLOCK_SIZE)
        return out
