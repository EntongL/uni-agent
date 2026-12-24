import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_max_scale_kernel(X, OUT, H, W, scale, ROWS,
                           BLOCK_W: tl.constexpr):
    r = tl.program_id(0)
    if r >= ROWS:
        return
    h = r % H
    base = r * W
    offs_w = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = offs_w < W
    x = tl.load(X + base + offs_w, mask=mask, other=0.0)
    keep = h >= offs_w  # torch.tril keeps element (h, w) when h >= w
    tril_x = tl.where(keep, x, 0.0)
    m = tl.maximum(x, tril_x)
    y = m * scale
    tl.store(OUT + base + offs_w, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, scaling_factor):
        super().__init__()
        self.in_channels = in_channels
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        scale = self.scaling_factor
        if isinstance(scale, torch.Tensor):
            scale = scale.item()

        ROWS = N * C * H
        BLOCK_W = max(16, triton.next_power_of_2(W))
        grid = (ROWS, triton.cdiv(W, BLOCK_W))
        _tril_max_scale_kernel[grid](
            x, out, H, W, scale, ROWS,
            BLOCK_W=BLOCK_W,
        )
        return out
