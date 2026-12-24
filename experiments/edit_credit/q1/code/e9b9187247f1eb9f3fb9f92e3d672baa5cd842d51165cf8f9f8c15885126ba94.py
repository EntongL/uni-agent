import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, H, W,
                           BLOCK_W: tl.constexpr):
    # grid: (B * H,). Each program handles one (b, h) row across all W.
    pid = tl.program_id(0)
    h = pid % H
    b = pid // H
    base = b * 3 * H * W
    w = tl.arange(0, BLOCK_W)
    mask = w < W
    # input position (b, c, h, w): row h is at offset h*W
    row = base + h * W
    x0 = tl.load(X + row + 0 * H * W + w, mask=mask, other=float('-inf'))
    x1 = tl.load(X + row + 1 * H * W + w, mask=mask, other=float('-inf'))
    x2 = tl.load(X + row + 2 * H * W + w, mask=mask, other=float('-inf'))
    x0 = tl.maximum(x0, 0.0)
    x1 = tl.maximum(x1, 0.0)
    x2 = tl.maximum(x2, 0.0)
    y0 = x0 * tl.exp(-1.702 * x0) / (1.0 + tl.exp(-1.702 * x0))
    y1 = x1 * tl.exp(-1.702 * x1) / (1.0 + tl.exp(-1.702 * x1))
    y2 = x2 * tl.exp(-1.702 * x2) / (1.0 + tl.exp(-1.702 * x2))
    acc = tl.maximum(tl.maximum(y0, y1), y2)
    # output ordered column-major: index = w * H + h  (transpose of h*W+w)
    tl.store(Out + b * H * W + w * H + h, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, HW), device=x.device, dtype=torch.float32)
        BLOCK_W = 128
        grid = (B * H,)
        _relu_gelu_max_kernel[grid](
            x, out, H, W,
            BLOCK_W=BLOCK_W,
            num_warps=4,
        )
        return out
