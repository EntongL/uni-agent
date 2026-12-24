import torch
import triton
import triton.language as tl


@triton.jit
def _nan_to_num_mul_kernel(X, Y, OUT, total_elements, BLOCK_SIZE: tl.constexpr, SCALE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elements
    xv = tl.load(X + offs, mask=mask)
    yv = tl.load(Y + offs, mask=mask)
    s = xv + yv
    # nan_to_num: NaN -> 0. NaN detection via s == s is False only for NaN.
    s = tl.where(s == s, s, tl.zeros_like(s))
    out = s * SCALE
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x, y):
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _nan_to_num_mul_kernel[grid](x, y, out, total, BLOCK_SIZE=BLOCK_SIZE, SCALE=self.scale_factor)
        return out
