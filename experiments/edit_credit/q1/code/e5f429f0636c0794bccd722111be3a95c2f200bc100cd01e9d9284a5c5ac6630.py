import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_addcmul_kernel(input_ptr, target_ptr, weight_ptr, bias_ptr, out_ptr,
                         numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    inp = tl.load(input_ptr + offs, mask=mask)
    tgt = tl.load(target_ptr + offs, mask=mask)
    diff = inp - tgt
    loss = diff * diff
    weight = tl.load(weight_ptr)
    bias = tl.load(bias_ptr)
    result = bias + weight * loss
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_average, reduce, reduction):
        super().__init__()
        self.size_average = size_average
        self.reduce = reduce
        self.reduction = reduction

    def forward(self, input, target, weight, bias):
        numel = input.numel()
        out = torch.empty_like(input)
        BLOCK = 1024
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _mse_addcmul_kernel[grid](input, target, weight, bias, out, numel,
                                  BLOCK=BLOCK)
        return out
