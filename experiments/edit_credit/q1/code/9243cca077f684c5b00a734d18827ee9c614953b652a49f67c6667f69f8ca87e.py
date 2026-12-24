import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_gelu_kernel(X, Out, N, clip_value, max_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, clip_value), max_value)
    # GELU (erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
    # erf via Abramowitz-Stegun 7.1.26 (max abs err ~1.5e-7).
    ax = tl.abs(x) * 0.7071067811865476
    t = 1.0 / (1.0 + 0.3275911 * ax)
    t2 = t * t
    t3 = t2 * t
    t4 = t2 * t2
    t5 = t4 * t
    poly = 0.254829592 * t - 0.284496736 * t2 + 1.421413741 * t3 - 1.453152027 * t4 + 1.061405429 * t5
    erf_pos = 1.0 - poly * tl.exp(-ax * ax)
    erf = tl.where(x < 0, -erf_pos, erf_pos)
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
