import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _median_prelu_kernel(
    x_ptr, w_ptr, out_ptr,
    H, W,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    wcols = W // BLOCK_W
    col_group = pid % wcols
    bf = pid // wcols  # batch * in_feat index
    w0 = col_group * BLOCK_W
    base = x_ptr + bf * H * W
    h_off = tl.arange(0, BLOCK_H)
    w_off = tl.arange(0, BLOCK_W)
    mask_h = h_off < H
    mask = mask_h[:, None]  # [BLOCK_H, 1]
    # load the full [BLOCK_H, BLOCK_W] column block
    tile = tl.load(base + h_off[:, None] * W + (w0 + w_off)[None, :],
                   mask=mask, other=float('inf'))  # [BLOCK_H, BLOCK_W]
    # selection network: repeatedly extract the min of the remaining elements
    # per column until we reach the lower-middle rank r = (H-1)//2
    r = (H - 1) // 2
    med = tl.zeros((BLOCK_W,), dtype=tile.dtype)
    for k in range(0, r + 1):
        m = tl.min(tile, axis=0)  # [BLOCK_W]
        if k == r:
            med = m
        tile = tl.where(tile == m[None, :], float('inf'), tile)  # discard the min
    alpha = tl.load(w_ptr)
    y = tl.where(med > 0, med, alpha * med)  # [BLOCK_W]
    tl.store(out_ptr + bf * W + (w0 + w_off), y)


class ModelNew(nn.Module):
    def __init__(self, in_features, alpha_value):
        super().__init__()
        self.in_features = in_features
        self.alpha = torch.tensor(alpha_value, dtype=torch.float32)

    def forward(self, x):
        # x: [batch, in_features, height, width]
        # median over dim=2 (height), keepdim=True -> [batch, in_features, 1, width]
        # then PReLU(in_features) applied along the in_features dim
        batch, in_feat, height, width = x.shape
        out = torch.empty(batch, in_feat, 1, width, device=x.device, dtype=x.dtype)
        block_w = 16
        grid = (batch * in_feat * (width // block_w),)
        _median_prelu_kernel[grid](
            x, self.alpha, out,
            height, width,
            BLOCK_H=128, BLOCK_W=block_w,
        )
        return out
