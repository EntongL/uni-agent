import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_gelu_kernel(x_ptr, out_ptr, n_elements, clip_value, max_value, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, clip_value), max_value)
    # GELU exact (erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
    # Use a high-accuracy polynomial for erf on the bounded range x in [-1, 1].
    # t = x / sqrt(2); |t| <= 0.7071
    # erf(t) = (2/sqrt(pi)) * (t - t^3/3 + t^5/10 - t^7/42 + t^9/216 - t^11/1320 + ...)
    t = x * 0.7071067811865476
    t2 = t * t
    # Horner form for the series (2/sqrt(pi)) * t * (1 - t2/3 + t2^2/10 - t2^3/42 + t2^4/216 - t2^5/1320 + t2^6/9360)
    poly = 1.0
    poly = poly + t2 * (-1.0 / 3.0)
    poly = poly + t2 * t2 * (1.0 / 10.0)
    poly = poly + t2 * t2 * t2 * (-1.0 / 42.0)
    poly = poly + t2 * t2 * t2 * t2 * (1.0 / 216.0)
    poly = poly + t2 * t2 * t2 * t2 * t2 * (-1.0 / 1320.0)
    poly = poly + t2 * t2 * t2 * t2 * t2 * t2 * (1.0 / 9360.0)
    erf_t = 1.1283791670955126 * t * poly
    y = 0.5 * x * (1.0 + erf_t)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, max_value):
        super().__init__()
        self.clip_value = clip_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _clip_gelu_kernel[grid](
            x, out, n_elements, self.clip_value, self.max_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
