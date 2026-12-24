import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_hardswish_kernel(x_ptr, out_ptr, multiplier, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    y = x * multiplier
    # Hardswish: x * relu6(x + 3) / 6
    y = y * tl.maximum(tl.minimum(y + 3.0, 6.0), 0.0) / 6.0
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier_value):
        super().__init__()
        self.multiplier = nn.Parameter(torch.tensor(multiplier_value))

    def forward(self, x):
        numel = x.numel()
        x_flat = x.reshape(-1)
        out = torch.empty_like(x_flat)
        mult = float(self.multiplier.item())
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _mul_hardswish_kernel[grid](
            x_flat, out, mult, numel, BLOCK_SIZE=BLOCK_SIZE
        )
        return out.reshape(x.shape)
