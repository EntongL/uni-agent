import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_approx(x):
    # Abramowitz & Stegun 7.1.26 based erf, |err| < 1.5e-7
    sign = tl.where(x < 0, -1.0, 1.0)
    ax = tl.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
               - 0.284496736) * t + 0.254829592) * t * tl.exp(-ax * ax)
    return sign * y


@triton.jit
def _relu_gelu_max_kernel(X, Out, C, HW,
                           BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    base = b * C * HW
    for tile in tl.range(0, HW, BLOCK_HW):
        hw = tile + tl.arange(0, BLOCK_HW)
        mask = hw < HW
        acc = tl.full([BLOCK_HW], float('-inf'), dtype=tl.float32)
        for c in tl.range(0, C):
            x = tl.load(X + base + c * HW + hw, mask=mask, other=float('-inf'))
            x = tl.maximum(x, 0.0)  # relu
            y = 0.5 * x * (1.0 + _erf_approx(x * 0.70710678118654752440))  # gelu
            acc = tl.maximum(acc, y)
        tl.store(Out + b * HW + hw, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, 1, H, W), device=x.device, dtype=torch.float32)
        BLOCK_HW = 256
        grid = (B,)
        _relu_gelu_max_kernel[grid](
            x, out, C, HW,
            BLOCK_HW=BLOCK_HW,
            num_warps=4,
        )
        return out
