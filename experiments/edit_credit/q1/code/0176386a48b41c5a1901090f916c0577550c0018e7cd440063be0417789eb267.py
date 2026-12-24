import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nonzero_isinf_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    nz = x != 0
    inf = tl.abs(x) == float("inf")
    tl.store(out_ptr + offs, inf, mask=nz)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty(N, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _nonzero_isinf_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
