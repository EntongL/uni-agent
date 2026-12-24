import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_lt_mask_kernel(x_ptr, out_ptr, t1, t2, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    ge = (x >= t1).to(x.dtype)
    lt = (x < t2).to(x.dtype)
    res = x * ge * lt
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold1, threshold2):
        super().__init__()
        self.threshold1 = threshold1
        self.threshold2 = threshold2

    def forward(self, x):
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _ge_lt_mask_kernel[grid](
            x, out, self.threshold1, self.threshold2, N, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
