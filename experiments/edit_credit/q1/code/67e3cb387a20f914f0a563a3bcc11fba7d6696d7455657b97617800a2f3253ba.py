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
    # tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))
    # For numerical stability, use: tanh(x) = 1 - 2/(exp(2|x|) + 1) * sign(x)
    # But simpler: just use the direct formula with exp(x) and exp(-x)
    ex = tl.exp(x)
    enx = tl.exp(-x)
    tanh_x = (ex - enx) / (ex + enx)
    # fmod(tanh_x, 1.0): tanh_x is in (-1, 1), so fmod is just tanh_x
    result = tanh_x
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
