import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf(x):
    # erf(x) via Abramowitz & Stegun 7.1.26, max abs error ~1.5e-7 over R.
    ax = tl.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    # ((((a4*t + a3)*t + a2)*t + a1)*t + a0)*t
    p = (((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592
    y = 1.0 - p * t * tl.exp(-(ax * ax))
    return tl.where(x >= 0, y, -y)


@triton.jit
def _gelu_sum_kernel(X, Out, N, BLOCK: tl.constexpr):
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    offs = tl.arange(0, BLOCK)
    for start in range(0, N, BLOCK):
        idx = start + offs
        mask = idx < N
        x = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        sqrt2 = 1.4142135623730951
        xg = 0.5 * x * (1.0 + _erf(x / sqrt2))
        acc += tl.where(mask, xg, 0.0)
    tl.store(Out, tl.sum(acc, axis=0))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1)
        N = x.numel()
        BLOCK = 1024
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _gelu_sum_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out
