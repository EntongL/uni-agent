import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def gelu_fmod_v3(x_ptr, out_ptr, n_elements, mod, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    xv = tl.load(x_ptr + offs, mask=mask)
    y = 0.5 * xv * (1.0 + tl.math.erf(xv * 0.7071067811865476))
    ym = y / mod
    trunc_ym = tl.where(ym >= 0, tl.math.floor(ym), tl.math.ceil(ym))
    res = y - trunc_ym * mod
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
        gelu_fmod_v3[grid](x, out, n_elements, self.mod, BLOCK=BLOCK)
        return out
