import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_addcmul_kernel(x_ptr, y_ptr, z_ptr, out_ptr, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    z = tl.load(z_ptr + offs, mask=mask)
    res = -x + y * z
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x, y, z):
        out = torch.empty_like(x)
        x = x.contiguous()
        y = y.contiguous()
        z = z.contiguous()
        total = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _neg_addcmul_kernel[grid](x, y, z, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
