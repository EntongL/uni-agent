import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# out = GELU( bilinear_upscale(x, scale) )
#
#   * the bilinear upscale is the framework's own F.interpolate
#         (mode="bilinear", align_corners=False), matching the reference op
#         exactly at the source-coordinate level;
#   * the GELU (the *exact* erf form, i.e. F.gelu default approximate='none')
#     is the custom operator and is computed in Triton, elementwise.
#
# GELU  g(v) = 0.5 * v * (1 + erf(v / sqrt(2)))
# ---------------------------------------------------------------------------
@triton.jit
def _gelu_kernel(X, OUT, N,
                 BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N

    v = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)

    # erf via Abramowitz & Stegun 7.1.26 (max abs err ~7e-7 on |t|<=6)
    #   erf(t) = sgn(t) * (1 - (a1 p + a2 p^2 + a3 p^3 + a4 p^4 + a5 p^5) e^{-u^2})
    #   u = |t|,  p = 1/(1 + 0.3275911 u)
    t = v * 0.7071067811865476   # v / sqrt(2)
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    u = tl.abs(t)
    p = 1.0 / (1.0 + 0.3275911 * u)
    p2 = p * p
    p3 = p2 * p
    p4 = p2 * p2
    p5 = p4 * p
    poly = a1 * p + a2 * p2 + a3 * p3 + a4 * p4 + a5 * p5
    e = tl.exp(-u * u)
    mag = 1.0 - poly * e
    erf = tl.where(t < 0, -mag, mag)

    out = 0.5 * v * (1.0 + erf)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        # reference bilinear upscale (align_corners=False is the F.interpolate
        # default and is what the reference Model uses)
        x = F.interpolate(x, scale_factor=self.scale_factor, mode=self.mode)

        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _gelu_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
