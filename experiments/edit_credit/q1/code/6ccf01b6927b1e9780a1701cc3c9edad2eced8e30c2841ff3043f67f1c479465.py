import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_addcmul_kernel(in_ptr, tgt_ptr, out_ptr, w_ptr, b_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(in_ptr + offs, mask=mask)
    t = tl.load(tgt_ptr + offs, mask=mask)
    diff = x - t
    mse = diff * diff
    w = tl.load(w_ptr)
    b = tl.load(b_ptr)
    result = b + w * mse
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_average, reduce, reduction):
        super().__init__()
        self.size_average = size_average
        self.reduce = reduce
        self.reduction = reduction

    def forward(self, input, target, weight, bias):
        input = input.contiguous()
        target = target.contiguous()
        out = torch.empty_like(input)
        n_elements = input.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _mse_addcmul_kernel[grid](input, target, out, weight, bias, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
