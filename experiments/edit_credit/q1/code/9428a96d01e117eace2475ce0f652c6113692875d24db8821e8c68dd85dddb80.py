import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_sigmoid_kernel(Xp, Op, total_n, BLOCK_SIZE: tl.constexpr):
    pid0 = tl.program_id(0)
    offs = pid0 * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_n
    x = tl.load(Xp + offs, mask=mask)
    xc = tl.ceil(x)
    # numerically safe sigmoid for ceil-ed value (bounded above for fp32)
    xc_c = tl.minimum(xc, 20.0)
    expterm = tl.exp(-xc_c)
    y = 1.0 / (1.0 + expterm)
    tl.store(Op + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        op = torch.empty_like(x)
        total_n = x.numel()
        BLOCK_SIZE = 512
        grid = ((total_n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _ceil_sigmoid_kernel[grid](x, op, total_n, BLOCK_SIZE=BLOCK_SIZE)
        return op
