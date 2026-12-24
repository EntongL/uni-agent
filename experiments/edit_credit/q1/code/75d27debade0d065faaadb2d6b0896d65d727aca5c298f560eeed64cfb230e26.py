import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # Input is a (batch, 1, height, width) tensor; the middle dim of size 1 is
    # squeezed. All 16384 elements are contiguous, so the squeezed view is a
    # flat length-n vector starting at the base pointer.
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
        n = x.numel()
        out = torch.empty((n,), device=x.device, dtype=x.dtype)
        _normalize_kernel[(1,)](x, out, n, BLOCK=1024)
        return out
