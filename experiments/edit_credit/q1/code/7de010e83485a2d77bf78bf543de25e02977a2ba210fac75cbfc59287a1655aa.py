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
    # GELU (erf form, matches nn.GELU default)
    gelu = 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))
    # fmod: x - y * trunc(x / y); trunc via int cast toward zero.
    # Both operands rounded to nearest -> within ~0.5 ULP of fmodf (closest pure-MLIR form).
    q = (gelu / mod).to(tl.int32).to(tl.float32)
    result = gelu - mod * q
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
