import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, C, H, W,
                           BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    base = b * C * H * W
    # max over the C channels of relu(gelu(x)) for each (h, w)
    # iterate over channels, accumulating elementwise max
    acc = tl.full([1], float('-inf'), dtype=tl.float32)
    for c in tl.range(0, C):
        # load the (H, W) plane for channel c
        hw = tl.arange(0, BLOCK_HW)
        mask = hw < (H * W)
        x = tl.load(X + base + c * H * W + hw, mask=mask, other=float('-inf'))
        x = tl.maximum(x, 0.0)  # relu
        # gelu: 0.5 * x * (1 + erf(x / sqrt(2)))
        y = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
        acc = tl.maximum(acc, tl.max(y, axis=0))
    # write the scalar max back to every (h, w) position (keepdim=True -> shape [1,1,H,W])
    hw = tl.arange(0, BLOCK_HW)
    mask = hw < (H * W)
    tl.store(Out + b * H * W + hw, tl.full([BLOCK_HW], acc, dtype=tl.float32), mask=mask)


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
