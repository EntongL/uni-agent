import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_sign_kernel(X, OUT, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    r = tl.maximum(x, 0.0)
    s = tl.where(r > 0.0, 1.0, 0.0)
    s = s.to(OUT.dtype.element_ty)
    tl.store(OUT + offs, s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _relu_sign_kernel[grid](x_flat, out_flat, total, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(1, 10)]


def get_init_inputs():
    return []
