import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mul_kernel(X, W, OUT, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel
    x = tl.load(X + offsets, mask=mask)
    w_val = tl.load(W)  # scalar tensor
    x_act = tl.maximum(x, 0.0)
    res = x_act * w_val
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, weight):
        x_contig = x.contiguous()
        out = torch.empty_like(x_contig)
        numel = x_contig.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _relu_mul_kernel[grid](x_contig, weight, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
