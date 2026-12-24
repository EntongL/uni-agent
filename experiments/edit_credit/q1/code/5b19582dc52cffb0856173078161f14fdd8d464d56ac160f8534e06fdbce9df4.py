import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_fmod_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # tanh
    e = tl.exp(2.0 * x)
    tanh_x = (e - 1.0) / (e + 1.0)
    # fmod by 1.0: x - floor(x) * 1.0 (works for negative too via trunc toward zero)
    result = tanh_x - tl.math.trunc(tanh_x)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _tanh_fmod_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
