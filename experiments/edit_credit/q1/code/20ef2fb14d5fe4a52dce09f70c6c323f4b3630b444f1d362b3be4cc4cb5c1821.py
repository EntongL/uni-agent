import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, C, H, W,
                           BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    base = b * C * H * W
    hw = tl.arange(0, BLOCK_HW)
    mask = hw < (H * W)
    # max over the C channels of relu(gelu(x)) for each (h, w)
    acc = tl.full([BLOCK_HW], float('-inf'), dtype=tl.float32)
    for c in tl.range(0, C):
        x = tl.load(X + base + c * H * W + hw, mask=mask, other=float('-inf'))
        x = tl.maximum(x, 0.0)  # relu
        # gelu: 0.5 * x * (1 + erf(x / sqrt(2)))
        y = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
        acc = tl.maximum(acc, y)
    tl.store(Out + b * H * W + hw, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, 1, H, W), device=x.device, dtype=torch.float32)
        BLOCK_HW = 1
        while BLOCK_HW < H * W:
            BLOCK_HW *= 2
        grid = (B,)
        _relu_gelu_max_kernel[grid](
            x, out, C, H, W,
            BLOCK_HW=BLOCK_HW,
            num_warps=4,
        )
        return out
