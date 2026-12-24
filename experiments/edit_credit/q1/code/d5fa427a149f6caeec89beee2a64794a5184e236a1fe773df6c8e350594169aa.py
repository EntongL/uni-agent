import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    total = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        total += x * x
    norm = tl.sqrt(tl.sum(total))
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, (x / norm).to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.reshape(x.shape[0] * x.shape[2] * x.shape[3])
        out = torch.empty_like(x)
        n = x.numel()
        _normalize_kernel[(1,)](x, out, n, BLOCK=1024)
        return out
