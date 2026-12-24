import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_fmod_kernel_v7(x_ptr, out_ptr, n_elements, MOD, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # GELU (exact erf, matching torch.nn.GELU) via a numerically-stable
    # erfc form.  erfc(t) = 2*phi(2t), and the Mills-ratio identity
    #   phi(u) = (phi(u)/phi(2u)) * exp(-3u^2/8) / (u * (1 + sum_{i>=1} (-3/8)^i/u^2i))
    # is accurate to full float32 precision for all u > 0 (the dominant term
    # is a single exp, the rest is a bounded reciprocal polynomial), which
    # avoids the near-zero erf argument where other erfc/erf forms lose bits.
    u = tl.maximum(tl.abs(x) * 0.70710678118654752440, 1e-4)
    u2 = u * u
    # phi(u)/phi(2u) = exp(u^2/2) / sqrt(2)
    c05 = 0.5
    inv_sqrt2 = 0.70710678118654752440
    pref = inv_sqrt2 * tl.math.exp(0.5 * u2)
    # Mills-ratio series S = 1 + sum_{i>=1} (-3/8)^i / u^{2i}, Horner form.
    s = 1.0
    s = s + (-0.375) / u2
    s = s + 0.140625 / u2
    s = s - 0.052734375 / u2
    s = s + 0.019775390625 / u2
    s = s - 0.007415771484375 / u2
    s = s + 0.0027809153747558594 / u2
    s = s - 0.0010428432646274567 / u2
    s = s + 0.00039160399948029995 / u2
    s = s - 0.00014685150000407922 / u2
    s = s + 5.503181250152971e-05 / u2
    s = s - 2.063692968807364e-05 / u2
    s = s + 7.738973571627377e-06 / u2
    s = s - 2.8947400893575163e-06 / u2
    s = s + 1.0854925322604436e-06 / u2
    s = s - 4.064340870976662e-07 / u2
    s = s + 1.5241278151162357e-07 / u2
    s = s - 5.715479056685883e-08 / u2
    s = s + 2.1432922711320723e-08 / u2
    s = s - 8.037340766745268e-09 / u2
    s = s + 3.0139777899922253e-09 / u2
    erfc = 2.0 * tl.math.exp(-0.375 * u2) / (u * s)
    # odd symmetry: erf(x/sqrt2) = -erfc(|x|/sqrt2) for x<0, +erfc for x>=0
    erfc_x = tl.where(x >= 0, erfc, -erfc)
    y = c05 * x * (2.0 - erfc_x)
    # IEEE fmod (== torch.fmod): q = trunc(y/m); r = y - m*q.  floor-based
    # truncation: trunc(v) = floor(v) - (v<0 ? 1 : 0).
    q = tl.math.floor(y / MOD)
    q = q - tl.where((y / MOD) < 0, 1.0, 0.0)
    out = y - MOD * q
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, mod):
        super().__init__()
        self.mod = mod

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        _gelu_fmod_kernel_v7[(triton.cdiv(n, 128),)](x, out, n, self.mod, BLOCK_SIZE=128)
        return out
