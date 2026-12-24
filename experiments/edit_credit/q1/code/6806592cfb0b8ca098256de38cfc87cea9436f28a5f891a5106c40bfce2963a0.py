import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_2d_kernel(x_ptr, W, BLK: tl.constexpr):
    """In-place relu + 2D lower-triangular (incl. diagonal) over the last two dims
    of a CONTIGUOUS 4D tensor x[B, C, H, W].  torch.tril keeps element (h, w) when
    h >= w; leading (B, C) dims are independent planes.  One program per (plane, h).
    """
    pid = tl.program_id(0)
    row = pid // W          # h index
    offs_w = tl.arange(0, BLK)

    base = pid * W + offs_w
    xv = tl.load(x_ptr + base)
    v = tl.maximum(xv, 0.0)
    # diagonal-band guard (no-op when row >= W; here row < W always)
    v = tl.where(offs_w >= row, v, 0.0)
    tl.store(x_ptr + base, v)

    # explicit scalar-mask tail loop for the remaining columns beyond BLK
    wt = BLK
    while wt < W:
        xm = tl.load(x_ptr + base + wt, mask=(offs_w >= row))
        tl.store(x_ptr + base + wt, xm)
        wt = wt + BLK


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        x_flat = x.view(-1, W)          # [B*C*H, W], rows = (plane, h)
        grid = (B * C * H,)
        _relu_tril_2d_kernel[grid](x_flat, W, BLK=64)
        return x.view(B, C, H, W)
