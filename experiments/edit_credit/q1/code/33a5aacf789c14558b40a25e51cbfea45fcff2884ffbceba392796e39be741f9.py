import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_fmod_kernel(x_ptr, out_ptr, numel, mod, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    # GELU (erf form)
    y = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
    # fmod (truncating): y - mod * trunc(y / mod)
    # trunc(v) = floor(v) if v >= 0 else -floor(-v)
    q = y / mod
    trunc_q = tl.where(q >= 0, tl.math.floor(q), -tl.math.floor(-q))
    result = y - mod * trunc_q
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, mod):
        super().__init__()
        self.mod = mod

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _gelu_fmod_kernel[grid](x, out, numel, self.mod, BLOCK=BLOCK)
        return out
