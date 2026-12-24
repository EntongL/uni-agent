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
    # GELU (erf form)
    sqrt_half = tl.sqrt(0.5)
    y = 0.5 * x * (1.0 + tl.math.erf(x * sqrt_half))
    # IEEE fmod: y - mod * trunc(y / mod), trunc rounds toward zero
    # trunc(v) = floor(v) if v >= 0 else -floor(-v)
    q_pos = tl.math.floor(y / mod)
    q_neg = -tl.math.floor(-y / mod)
    q = tl.where(y >= 0, q_pos, q_neg)
    result = y - mod * q
    tl.store(out_ptr + offs, result, mask=mask)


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
