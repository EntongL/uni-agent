import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_addcmul_kernel(input_ptr, target_ptr, weight_ptr, bias_ptr, out_ptr,
                        N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    inp = tl.load(input_ptr + offs, mask=mask)
    tgt = tl.load(target_ptr + offs, mask=mask)
    w = tl.load(weight_ptr)
    b = tl.load(bias_ptr)
    diff = inp - tgt
    loss = diff * diff
    res = b + w * loss
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_average, reduce, reduction):
        super().__init__()
        self.size_average = size_average
        self.reduce = reduce
        self.reduction = reduction

    def forward(self, input, target, weight, bias):
        out = torch.empty_like(input)
        N = input.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mse_addcmul_kernel[grid](input, target, weight, bias, out, N,
                                  BLOCK_SIZE=BLOCK_SIZE)
        return out
