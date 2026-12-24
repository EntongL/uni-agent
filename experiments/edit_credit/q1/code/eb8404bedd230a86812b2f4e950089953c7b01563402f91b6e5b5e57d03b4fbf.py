import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_exp_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    tl.store(out_ptr + offs, tl.exp(x).to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        _diag_exp_kernel[(triton.cdiv(N, BLOCK_SIZE),)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
