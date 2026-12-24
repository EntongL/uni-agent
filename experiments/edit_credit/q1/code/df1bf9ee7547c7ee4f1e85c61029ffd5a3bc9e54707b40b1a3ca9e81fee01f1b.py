import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm_forward(x_ptr, weight_ptr, bias_ptr, out_ptr,
                       N, C, H, W, eps,
                       BLOCK_SIZE: tl.constexpr):
    # each program handles one (n, c) slice, computing mean/var over HW then normalizing
    n = tl.program_id(0)
    c = tl.program_id(1)

    hw = H * W
    base = x_ptr + (n * C + c) * hw

    # compute sum and sumsq over all HW elements
    total = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    total_sq = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    # loop over hw in blocks, accumulate scalar reductions
    sum_acc = 0.0
    sumsq_acc = 0.0
    for start in tl.range(0, hw, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < hw
        vals = tl.load(base + offs, mask=mask)
        sum_acc += tl.sum(vals)
        sumsq_acc += tl.sum(vals * vals)

    mean = sum_acc / hw
    var = sumsq_acc / hw - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    gamma = tl.load(weight_ptr + c)
    beta = tl.load(bias_ptr + c)

    for start in tl.range(0, hw, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < hw
        vals = tl.load(base + offs, mask=mask)
        y = (vals - mean) * rstd * gamma + beta
        tl.store(out_ptr + (n * C + c) * hw + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_channels, height, width):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features)
        self.num_channels = num_channels
        self.height = height
        self.width = width

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        eps = self.bn.eps
        BLOCK_SIZE = 1024
        grid = (N, C)
        _batchnorm_forward[grid](x, self.bn.weight, self.bn.bias, out,
                                 N, C, H, W, eps,
                                 BLOCK_SIZE=BLOCK_SIZE)
        return out
