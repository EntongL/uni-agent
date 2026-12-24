import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # elementwise sign -> s in {-1, 0, 1}
    s = (x > 0).to(tl.float32) - (x < 0).to(tl.float32)

    # Accurate fp32 erf via Abramowitz & Stegun 7.1.26, Horner in the
    # reciprocal argument z = 1/t.  t = s / sqrt(2).
    sqrt2 = 1.4142135623730951
    t = s / sqrt2
    z = 1.0 / t
    # polynomial in z
    p = z
    p = p * z + 2.515517
    p = p * z + 0.802853
    p = p * z + 0.010328
    p = p * z - 0.280676
    p = p * z + 0.003652
    p = p * z + 0.000432
    p = p * z - 0.000348
    p = p * z + 0.000024
    poly = p * z
    # erf(t) = 1 - poly * exp(-t^2); for t = +/- 1/sqrt(2), t^2 = 0.5
    erf_val = 1.0 - poly * 0.6065306597126334

    # gelu erf mode: 0.5 * s * (1 + erf(s / sqrt(2)))
    r = 0.5 * s * (1.0 + erf_val)
    tl.store(out_ptr + offsets, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _sign_gelu_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
