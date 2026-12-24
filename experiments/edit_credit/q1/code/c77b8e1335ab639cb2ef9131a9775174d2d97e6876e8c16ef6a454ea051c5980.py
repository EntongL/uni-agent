import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_fmod_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    # tanh via exp: tanh(x) = (e^x - e^-x) / (e^x + e^-x)
    ex = tl.exp(x)
    emx = tl.exp(-x)
    tanh_x = (ex - emx) / (ex + emx)
    # fmod by 1.0: fractional part, sign follows dividend
    result = tl.math.fmod(tanh_x, 1.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 1024
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _tanh_fmod_kernel[(grid,)](x, out, numel, BLOCK=BLOCK)
        return out
