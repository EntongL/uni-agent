import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_fmod_kernel(x_ptr, out_ptr, n_elements, mod, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # Compute in float64 for accuracy, then cast back to float32
    x64 = x.to(tl.float64)
    y64 = 0.5 * x64 * (1.0 + tl.math.erf(x64 * 0.7071067811865476))
    # fmod in float64
    ym64 = y64 / mod
    trunc_ym64 = tl.where(ym64 >= 0, tl.math.floor(ym64), tl.math.ceil(ym64))
    res64 = y64 - trunc_ym64 * mod
    res = res64.to(tl.float32)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, mod):
        super().__init__()
        self.mod = mod

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _gelu_fmod_kernel[grid](x, out, n_elements, self.mod, BLOCK=BLOCK)
        return out
