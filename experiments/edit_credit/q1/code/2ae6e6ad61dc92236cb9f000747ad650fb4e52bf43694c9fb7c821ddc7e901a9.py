import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_silu_kernel(X, OUT, THRESHOLD, total_elems, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems
    x = tl.load(X + offs, mask=mask)
    gt = x > THRESHOLD
    sig = tl.sigmoid(x)
    silu = x * sig
    res = tl.where(gt, silu, x)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold):
        super().__init__()
        self.input_dim = input_dim
        self.threshold = float(threshold)

    def forward(self, x):
        out = torch.empty_like(x)
        total_elems = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total_elems, BLOCK_SIZE),)
        _where_silu_kernel[grid](x, out, self.threshold, total_elems, BLOCK_SIZE=BLOCK_SIZE)
        return out
