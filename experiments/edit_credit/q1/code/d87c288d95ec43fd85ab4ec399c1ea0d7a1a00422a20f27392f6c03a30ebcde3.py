import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_reshape_kernel(X, Y, B, H, W, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (H * W)
    rem = pid % (H * W)
    i = rem // W
    j = rem % W

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < W
    base = X + (b * H + i) * W
    x = tl.load(base + offs, mask=mask)
    keep = (offs >= j) & mask
    y = tl.where(keep, x, 0.0)
    tl.store(Y + (b * H + i) * W + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W = x.shape
        out = torch.empty((B, H * W), device=x.device, dtype=x.dtype)
        grid = (B * H * W,)
        _triu_reshape_kernel[grid](x, out, B, H, W, BLOCK_SIZE=triton.next_power_of_2(W))
        return out
