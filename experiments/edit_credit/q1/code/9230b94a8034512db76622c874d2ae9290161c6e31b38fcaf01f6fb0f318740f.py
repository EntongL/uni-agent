import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    acc = tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty)
    total = tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty)
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        acc += x
        total += x * x
    norm = tl.sqrt(tl.sum(total))
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        tl.store(out_ptr + offs, x / norm, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = torch.squeeze(x)
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        _normalize_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out
