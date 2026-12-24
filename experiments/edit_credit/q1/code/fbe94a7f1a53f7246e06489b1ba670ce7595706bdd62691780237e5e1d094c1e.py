import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_triu_kernel(x_ptr, out_ptr, R, C, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = R * C
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # NaN-safe elementwise acos matching torch.acos on the same input domain
    x_acos = tl.where(tl.isnan(x), 0.0, tl.acos(x))
    r = offs // C
    c = offs - r * C
    # torch.triu keeps r <= c (upper triangle incl. diagonal), zeros strict lower
    triu_mask = (c >= r) & mask
    out = tl.where(triu_mask, x_acos, 0.0)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        shape = x.shape
        C = shape[-1]
        R = shape[-2]
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _acos_triu_kernel[grid](x, out, R, C, BLOCK_SIZE=BLOCK_SIZE)
        return out
