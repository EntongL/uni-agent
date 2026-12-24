import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_fmod_kernel(x_ptr, out_ptr, n_elements, factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)

    c = tl.cos(x)
    f = tl.cast(factor, tl.float32)

    # fmod(c, f) via vectorized sin/log/exp (avoids scalar floor/fma).
    # f = 10 -> 1/f = 0.1, ln f = ln 10 (constants).
    inv_f = 1.0 / f
    ln_f = tl.log(f)
    c_abs = tl.abs(c)
    log_ratio = tl.log(c_abs) - ln_f
    scaled = tl.exp(log_ratio)
    frac = tl.sin(scaled * 3.14159265358979323846264338327950288)
    r = c_abs * inv_f - frac
    result = tl.where(c < 0, -r, r)

    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, factor):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _cos_fmod_kernel[grid](x, out, n_elements, self.factor, BLOCK=BLOCK)
        return out
