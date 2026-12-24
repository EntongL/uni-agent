import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_addcmul_kernel(inp_ptr, target_ptr, weight_ptr, bias_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(inp_ptr + offs, mask=mask)
    b = tl.load(target_ptr + offs, mask=mask)
    sq = (a - b) * (a - b)
    w = tl.load(weight_ptr)
    bs = tl.load(bias_ptr)
    res = bs + w * sq
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_average, reduce, reduction):
        super().__init__()

    def forward(self, input, target, weight, bias):
        out = torch.empty_like(input)
        n = input.numel()
        BLOCK = 128
        grid = ((n + BLOCK - 1) // BLOCK,)
        _mse_addcmul_kernel[grid](input, target, weight, bias, out, n, BLOCK=BLOCK)
        return out
