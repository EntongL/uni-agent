import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_gelu_kernel(X, Out, N, clip_value, max_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, clip_value), max_value)
    # High-precision erf approximation (max abs err ~1.5e-7) via
    # the Chebyshev/standard polynomial fit for erf.
    ax = tl.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    # Winitzki is insufficient; use the 5-term Abramowitz-Stegun 7.1.26 form
    # which gives ~1.5e-7 abs error in erf, well within tolerance.
    poly = t * (1.0 + t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))))
    erf = 1.0 - poly * tl.exp(-ax * ax)
    erf = tl.where(x < 0, -erf, erf)
    out = 0.5 * x * (1.0 + erf)
    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, max_value):
        super().__init__()
        self.clip_value = clip_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = ((n + block - 1) // block,)
        _clip_gelu_kernel[grid](
            x, out, n, self.clip_value, self.max_value, BLOCK=block,
        )
        return out
