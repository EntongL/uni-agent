import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_kernel(X, OUT, C, H, W,
                      TILE_H: tl.constexpr, TILE_W: tl.constexpr):
    bc = tl.program_id(0)   # flattened batch*channel index
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    # row/col index within the [H, W] slice
    offs_h = pid_h * TILE_H + tl.arange(0, TILE_H)
    offs_w = pid_w * TILE_W + tl.arange(0, TILE_W)

    h_mask = offs_h < H
    w_mask = offs_w < W

    # offset into the [H, W] slice for the (b,c) pair flattened into bc
    base = bc * H * W
    idx = base + (offs_h[:, None] * W) + offs_w[None, :]
    mask = h_mask[:, None] & w_mask[None, :]

    val = tl.load(X + idx, mask=mask, other=0.0)
    val = tl.maximum(val, 0.0)  # relu

    # torch.tril on the last two dims: keep where h >= w
    tril_mask = offs_h[:, None] >= offs_w[None, :]
    val = tl.where(tril_mask, val, 0.0)

    tl.store(OUT + idx, val, mask=mask)


def _relu_tril_launch(x):
    out = torch.empty_like(x)
    B, C, H, W = x.shape
    TILE_H = 32
    TILE_W = 32
    grid = (B * C, triton.cdiv(H, TILE_H), triton.cdiv(W, TILE_W))
    _relu_tril_kernel[grid](x, out, C, H, W, TILE_H=TILE_H, TILE_W=TILE_W)
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        return _relu_tril_launch(x)
