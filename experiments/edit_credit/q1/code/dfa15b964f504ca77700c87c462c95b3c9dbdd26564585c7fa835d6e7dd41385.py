import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf(x):
    # High-accuracy erf via the Abramowitz & Stegun 7.1.26 series,
    # max abs error ~1.5e-7 over the real line.
    sign = tl.where(x >= 0, 1.0, -1.0)
    ax = tl.abs(x)
    p = 0.3275911
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    t = 1.0 / (1.0 + p * ax)
    poly = ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t
    return sign * (1.0 - poly * tl.exp(-ax * ax))


@triton.jit
def _gelu_sum_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(pid * BLOCK, numel, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < numel
        x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float64)
        sqrt_half = 0.70710678118654752
        erf = _erf(x * sqrt_half)
        gelu = 0.5 * x * (1.0 + erf)
        acc += gelu.to(tl.float32)
    partial = tl.sum(acc, axis=0)
    tl.atomic_add(out_ptr, partial)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(1, dtype=torch.float32, device=x.device)
        numel = x.numel()
        BLOCK = 256
        grid = (256,)
        _gelu_sum_kernel[grid](x, out, numel, BLOCK=BLOCK, num_warps=4)
        return out[0]
