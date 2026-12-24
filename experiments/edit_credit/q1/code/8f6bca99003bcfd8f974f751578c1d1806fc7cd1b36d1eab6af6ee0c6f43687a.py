import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kern(inp_ptr, tgt_ptr, out_ptr, weight, bias, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    i = tl.load(inp_ptr + offs, mask=mask, other=0)
    t = tl.load(tgt_ptr + offs, mask=mask, other=0)
    diff = i - t
    mse = diff * diff
    res = bias + weight * mse
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_average, reduce, reduction):
        super().__init__()
        self.size_average = size_average
        self.reduce = reduce
        self.reduction = reduction

    def forward(self, input, target, weight, bias):
        out = torch.empty_like(input)
        total = input.numel()
        BLOCK = 256
        grid = ((total + BLOCK - 1) // BLOCK,)
        _kern[grid](input, target, out, float(weight), float(bias), total, BLOCK)
        return out
