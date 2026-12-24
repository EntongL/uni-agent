import torch
import torch.nn as nn
import triton
import triton.language as tl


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
            x = tl.load(X + base + c * HW + hw, mask=mask, other=float('-inf')).to(tl.float64)
            x = tl.maximum(x, 0.0)  # relu
            # gelu in float64 for accurate max selection, then round to float32
            y = 0.5 * x * (1.0 + tl.math.erf(x * 0.70710678118654752440))
            acc = tl.maximum(acc, y.to(tl.float32))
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
