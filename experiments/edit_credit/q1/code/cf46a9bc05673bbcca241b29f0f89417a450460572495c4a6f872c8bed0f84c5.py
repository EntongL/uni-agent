import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_sign_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.sigmoid(x)
    res = tl.where(s > 0.5, 1.0, -1.0)
    res = res.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        x = x.contiguous()
        out = out.contiguous()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _sigmoid_sign_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
