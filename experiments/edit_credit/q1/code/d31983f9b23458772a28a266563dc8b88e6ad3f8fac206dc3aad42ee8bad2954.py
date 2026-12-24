import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_lt_mask_kernel(x_ptr, out_ptr, N,
                       t1, t2,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    ge = x >= t1
    lt = x < t2
    y = tl.where(ge & lt, x, 0.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold1, threshold2):
        super().__init__()
        self.threshold1 = threshold1
        self.threshold2 = threshold2

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _ge_lt_mask_kernel[grid](x, out, N, self.threshold1, self.threshold2,
                                 BLOCK_SIZE=BLOCK_SIZE)
        return out
