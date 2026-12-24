import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_where_silu_kernel(X, Out, numel, thr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < numel
    xv = tl.load(X + offs, mask=valid, other=0.0)
    silu = xv / (1.0 + tl.exp(-xv))
    gt = xv > thr
    res = tl.where(gt, silu, xv)
    tl.store(Out + offs, res, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold):
        super().__init__()
        self.input_dim = input_dim
        self.threshold = float(threshold)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 128
        total_blocks = triton.cdiv(numel, BLOCK_SIZE)
        _gt_where_silu_kernel[(total_blocks,)](
            x, out, numel, self.threshold, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
