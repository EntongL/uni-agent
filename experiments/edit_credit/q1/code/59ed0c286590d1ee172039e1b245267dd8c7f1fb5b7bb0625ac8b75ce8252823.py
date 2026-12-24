import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_reshape_kernel(X, Y, B, H, W, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (H * W)
    r = pid % (H * W)
    h = r // W
    w = r % W

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < W
    base = X + (b * H + h) * W
    vals = tl.load(base + offs, mask=mask)
    keep = (w >= offs) & mask
    vals = tl.where(keep, vals, 0.0)
    tl.store(Y + pid * BLOCK_SIZE + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W = x.shape
        y = torch.empty((B, H * W), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(W)
        _triu_reshape_kernel[(B * H * W,)](x, y, B, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return y
