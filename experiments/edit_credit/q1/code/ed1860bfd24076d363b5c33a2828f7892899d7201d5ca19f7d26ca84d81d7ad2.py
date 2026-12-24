import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_addcmul_kernel(input_ptr, target_ptr, weight_ptr, bias_ptr, out_ptr,
                         n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    inp = tl.load(input_ptr + offs, mask=mask)
    tgt = tl.load(target_ptr + offs, mask=mask)
    w = tl.load(weight_ptr)
    b = tl.load(bias_ptr)
    diff = inp - tgt
    loss = diff * diff
    result = b + w * loss
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_average, reduce, reduction):
        super().__init__()
        self.size_average = size_average
        self.reduce = reduce
        self.reduction = reduction

    def forward(self, input, target, weight, bias):
        out = torch.empty_like(input)
        n_elements = input.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _mse_addcmul_kernel[grid](input, target, weight, bias, out,
                                  n_elements, BLOCK=BLOCK)
        return out
