import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def gelu_fmod_v2(x_ptr, out_ptr, n_elements, mod, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    xv = tl.load(x_ptr + offs, mask=mask)
    # GELU via tanh approximation (matches PyTorch approximate='tanh')
    # gelu_tanh(x) = 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))
    # But reference uses exact GELU, so use erf form
    # Try: compute erf via polynomial in x^2 for |x|<3, clamp otherwise
    c = 0.7071067811865476
    z = xv * c
    z2 = z * z
    # Use a high-degree polynomial for erf(z) valid for |z| < 4
    # erf(z) = z * (b0 + b1*z2 + b2*z2^2 + ... + bN*z2^N)
    # Coefficients from the Maclaurin series: erf(z) = (2/sqrt(pi)) * sum (-1)^n z^(2n+1)/(n!(2n+1))
    # = z * (2/sqrt(pi)) * sum (-1)^n z^(2n)/(n!(2n+1))
    # Let w = z2, then: erf(z) = z * (2/sqrt(pi)) * (1 - w/3 + w^2/10 - w^3/42 + w^4/216 - w^5/1320 + w^6/10368 - w^7/94752 + w^8/1036800 - ...)
    two_over_sqrt_pi = 1.1283791670955126
    # Horner evaluation of the series in w=z2
    # Terms: 1, -1/3, 1/10, -1/42, 1/216, -1/1320, 1/10368, -1/94752, 1/1036800, -1/13168128, 1/185794560
    s = -0.00000000538235294117647  # -1/185794560
    s = s * z2 + 0.00000007593947368421053  # 1/13168128
    s = s * z2 - 0.0000009645061728395062  # -1/1036800
    s = s * z2 + 0.000010553854304635762  # 1/94752
    s = s * z2 - 0.00009645061728395062  # -1/10368
    s = s * z2 + 0.0007575757575757576  # 1/1320
    s = s * z2 - 0.00462962962962963  # -1/216
    s = s * z2 + 0.02380952380952381  # 1/42
    s = s * z2 - 0.1  # -1/10
    s = s * z2 + 0.3333333333333333  # 1/3
    s = s * z2 + 1.0  # 1
    erf_z = z * two_over_sqrt_pi * s
    # Clamp for large |z|
    erf_z = tl.minimum(tl.maximum(erf_z, -1.0), 1.0)
    y = 0.5 * xv * (1.0 + erf_z)
    # fmod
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
        BLOCK = 2048
        grid = (triton.cdiv(n_elements, BLOCK),)
        gelu_fmod_v2[grid](x, out, n_elements, self.mod, BLOCK=BLOCK)
        return out
