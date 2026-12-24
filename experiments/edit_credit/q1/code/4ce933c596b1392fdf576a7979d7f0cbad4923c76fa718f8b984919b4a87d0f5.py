import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_fmod_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # tanh via exp2 with log2(e) scaling for natural exp
    LOG2E = 1.4426950408889634
    exp_x = tl.exp2(x * LOG2E)
    exp_neg_x = tl.exp2(-x * LOG2E)
    tanh_x = (exp_x - exp_neg_x) / (exp_x + exp_neg_x)
    # fmod(tanh_x, 1.0) = tanh_x - floor(tanh_x)
    result = tanh_x - tl.floor(tanh_x)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_fmod_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
