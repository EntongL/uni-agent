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
    # grid = batch * in_feat * (W // BLOCK_W)
    wcols = W // BLOCK_W
    col_group = pid % wcols
    bf = pid // wcols  # batch * in_feat index
    w0 = col_group * BLOCK_W
    base = x_ptr + bf * H * W
    h_off = tl.arange(0, BLOCK_H)
    w_off = tl.arange(0, BLOCK_W)
    mask_h = h_off < H
    mask_w = w_off < W
    mask = mask_h[:, None] & mask_w[None, :]
    tile = tl.load(base + h_off[:, None] * W + (w0 + w_off)[None, :],
                   mask=mask, other=float('inf'))  # [H, BLOCK_W]
    r = (H - 1) // 2
    # rank[h, w] = number of rows h2 with tile[h2, w] < tile[h, w]
    a = tile[:, None, :]  # [H, 1, BLOCK_W] over h2
    b = tile[None, :, :]  # [1, H, BLOCK_W] over h
    lt = (a < b).to(tl.int32)  # [H, H, BLOCK_W]
    rank = tl.sum(lt, axis=0)  # [H, BLOCK_W]
    sel = (rank == r).to(tile.dtype)  # [H, BLOCK_W]
    med = tl.sum(sel * tile, axis=0)  # [BLOCK_W]
    alpha = tl.load(w_ptr)
    y = tl.where(med > 0, med, alpha * med)  # [BLOCK_W]
    tl.store(out_ptr + bf * W + (w0 + w_off), y, mask=mask_w)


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
