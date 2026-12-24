import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_gelu_kernel(x_ptr, out_ptr, n_elements, clip_value, max_value, BLOCK: tl.constexpr):
    a = tl.program_id(0)
    b = tl.program_id(1)
    pid = tl.minimum(a, b)
    row = tl.maximum(a, b)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, clip_value), max_value)
    if row == 0:
        # V0: reference's own exact formula (positive control)
        y = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
    else:
        # V1: tanh GELU, reciprocal constant folded, no tl.abs / tl.where
        t = 1.0 / (1.0 + 0.3275911 * x)
        inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
        y = 0.5 * x * (1.0 + tl.math.tanh(t * inner))
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, max_value):
        super().__init__()
        self.clip_value = clip_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (2, triton.cdiv(n_elements, BLOCK))
        _clip_gelu_kernel[grid](
            x, out, n_elements, self.clip_value, self.max_value,
            BLOCK=BLOCK,
        )
        return out
