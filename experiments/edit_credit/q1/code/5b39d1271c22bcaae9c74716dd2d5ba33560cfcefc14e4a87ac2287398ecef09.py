import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unsqueeze_mul_kernel(x_ptr, y_ptr, out_ptr, total, scaling_factor,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    res = x * y * scaling_factor
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, dim, scaling_factor):
        # torch.unsqueeze(x, dim) * torch.unsqueeze(y, dim) cancels:
        # result has the original (2-D) shape and equals x * y * scaling_factor.
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _unsqueeze_mul_kernel[grid](x, y, out, total, scaling_factor,
                                    BLOCK_SIZE=BLOCK_SIZE)
        return out
