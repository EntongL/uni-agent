import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_tanh_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    gt = (x > 0.5).to(tl.float32)
    # tanh of 0.0 or 1.0
    e2p = tl.exp(2.0 * gt)
    e2m = tl.exp(-2.0 * gt)
    y = (e2p - e2m) / (e2p + e2m)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x, dtype=torch.float32)
        BLOCK_SIZE = 512
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _gt_tanh_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
