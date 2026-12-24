import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf(x):
    # Abramowitz-Stegun 7.1.26 approximation (max err ~1.5e-7)
    sign = tl.where(x < 0, -1.0, 1.0)
    ax = tl.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
               - 0.284496736) * t + 0.254829592) * t * tl.exp(-(ax * ax))
    return sign * y


@triton.jit
def _gelu_sum_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    gelu = 0.5 * x * (1.0 + _erf(x * 0.7071067811865476))
    local = tl.sum(gelu)
    tl.atomic_add(out_ptr, local)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numel = x.numel()
        out = torch.zeros((), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _gelu_sum_kernel[grid](x, out, numel, BLOCK=BLOCK, num_warps=4)
        return out
