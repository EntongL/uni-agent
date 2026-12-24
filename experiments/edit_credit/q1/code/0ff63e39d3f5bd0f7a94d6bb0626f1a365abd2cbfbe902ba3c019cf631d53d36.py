import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_addcmul_kernel(input_ptr, target_ptr, out_ptr, weight_ptr, bias_ptr,
                        numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    inp = tl.load(input_ptr + offs, mask=mask)
    tgt = tl.load(target_ptr + offs, mask=mask)
    diff = inp - tgt
    sq = diff * diff
    w = tl.load(weight_ptr)
    b = tl.load(bias_ptr)
    res = b + w * sq
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_average, reduce, reduction):
        super().__init__()
        self.size_average = size_average
        self.reduce = reduce
        self.reduction = reduction

    def forward(self, input, target, weight, bias):
        input = input.contiguous()
        target = target.contiguous()
        numel = input.numel()
        out = torch.empty_like(input)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _mse_addcmul_kernel[grid](input, target, out, weight, bias, numel,
                                  BLOCK_SIZE=BLOCK_SIZE)
        return out
