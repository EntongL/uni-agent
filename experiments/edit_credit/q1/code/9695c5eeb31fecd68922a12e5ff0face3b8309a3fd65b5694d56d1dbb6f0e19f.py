import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_min_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    one = tl.full([BLOCK], 1.0, dtype=x.dtype)
    half_pi = 1.5707963267948966
    # acos(x) = 2 * atan2(sqrt(1 - x^2), sqrt(1 + x^2))
    # atan2(a, b) = atan(a / b) for b > 0
    # atan(t) = 0.5 * ln((1 + t) / (1 - t)) for t in [0, 1)
    s1 = tl.sqrt(tl.maximum(one - x * x, 0.0))
    s2 = tl.sqrt(one + x * x)
    t = s1 / s2  # in [0, 1), 0 only at x = +/-1
    t = tl.minimum(t, 0.9999999999999999)
    atan_t = 0.5 * tl.log((one + t) / (one - t))
    acos_x = 2.0 * atan_t
    result = tl.minimum(acos_x, y)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _acos_min_kernel[grid](x, y, out, n_elements, BLOCK=BLOCK)
        return out
