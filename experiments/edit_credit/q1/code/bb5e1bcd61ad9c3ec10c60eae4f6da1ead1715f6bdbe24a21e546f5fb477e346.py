import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_max_scale_kernel(X, OUT, H, W, HW, scale,
                           BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    b = tl.program_id(0)
    ph = tl.program_id(1)
    pw = tl.program_id(2)
    base = b * HW

    h0 = ph * BLOCK_H
    w0 = pw * BLOCK_W
    h_idx = h0 + tl.arange(0, BLOCK_H)
    w_idx = w0 + tl.arange(0, BLOCK_W)

    row_mask = h_idx < H
    col_mask = w_idx < W
    mask = row_mask[:, None] & col_mask[None, :]

    offs = base + h_idx[:, None] * W + w_idx[None, :]
    x = tl.load(X + offs, mask=mask, other=0.0)

    # torch.tril on the last two dims keeps element (h, w) when h >= w
    keep = h_idx[:, None] >= w_idx[None, :]
    tril_x = tl.where(keep, x, 0.0)
    m = tl.maximum(x, tril_x)
    y = m * scale
    tl.store(OUT + offs, y, mask=mask)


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

        BC = N * C
        HW = H * W
        BLOCK_H = triton.next_power_of_2(triton.cdiv(H, 4))
        BLOCK_W = triton.next_power_of_2(triton.cdiv(W, 4))
        if BLOCK_H < 16:
            BLOCK_H = 16
        if BLOCK_W < 16:
            BLOCK_W = 16

        grid = (BC, triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))
        _tril_max_scale_kernel[grid](
            x, out, H, W, HW, scale,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
