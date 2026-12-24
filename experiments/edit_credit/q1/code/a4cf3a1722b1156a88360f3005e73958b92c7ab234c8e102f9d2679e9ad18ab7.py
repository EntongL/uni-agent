import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _partial_kernel(x_ptr, partial_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(partial_ptr + pid, tl.sum(x * x))


@triton.jit
def _finalize_kernel(x_ptr, partial_ptr, out_ptr, n, npart, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    pmask = offs < npart
    norm = tl.sqrt(tl.sum(tl.load(partial_ptr + offs, mask=pmask, other=0.0)))
    idx = tl.program_id(0)
    eoffs = idx * BLOCK + offs
    emask = eoffs < n
    x = tl.load(x_ptr + eoffs, mask=emask, other=0.0)
    tl.store(out_ptr + eoffs, x / norm, mask=emask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = torch.squeeze(x)
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        npart = (n + BLOCK - 1) // BLOCK
        partial = torch.empty(npart, device=x.device, dtype=x.dtype)
        _partial_kernel[(npart,)](x, partial, n, BLOCK=BLOCK)
        _finalize_kernel[(npart,)](x, partial, out, n, npart, BLOCK=BLOCK)
        return out
