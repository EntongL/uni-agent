import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, HW,
                           BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    base = b * 3 * HW
    for tile in tl.range(0, HW, BLOCK_HW):
        hw = tile + tl.arange(0, BLOCK_HW)
        mask = hw < HW
        # load each channel as a 1-D row and reduce over channels explicitly
        x0 = tl.load(X + base + 0 * HW + hw, mask=mask, other=float('-inf'))
        x1 = tl.load(X + base + 1 * HW + hw, mask=mask, other=float('-inf'))
        x2 = tl.load(X + base + 2 * HW + hw, mask=mask, other=float('-inf'))
        # relu
        x0 = tl.maximum(x0, 0.0)
        x1 = tl.maximum(x1, 0.0)
        x2 = tl.maximum(x2, 0.0)
        # tanh GELU approximation: gelu(x) = x * sigmoid(1.702 * x), x >= 0
        y0 = x0 * tl.exp(-1.702 * x0) / (1.0 + tl.exp(-1.702 * x0))
        y1 = x1 * tl.exp(-1.702 * x1) / (1.0 + tl.exp(-1.702 * x1))
        y2 = x2 * tl.exp(-1.702 * x2) / (1.0 + tl.exp(-1.702 * x2))
        acc = tl.maximum(tl.maximum(y0, y1), y2)
        tl.store(Out + b * HW + hw, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, HW), device=x.device, dtype=torch.float32)
        BLOCK_HW = 256
        grid = (B,)
        _relu_gelu_max_kernel[grid](
            x, out, HW,
            BLOCK_HW=BLOCK_HW,
            num_warps=4,
        )
        return out
