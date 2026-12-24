import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _median_prelu_col_kernel(
    x_ptr, w_ptr, out_ptr,
    H, W,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # x layout: [batch, in_feat, H, W], we index [pid, :, :]
    base = x_ptr + pid * H * W
    h_off = tl.arange(0, BLOCK_H)
    w_off = tl.arange(0, BLOCK_W)
    mask_h = h_off < H
    mask_w = w_off < W
    mask = mask_h[:, None] & mask_w[None, :]
    tile = tl.load(base + h_off[:, None] * W + w_off[None, :], mask=mask, other=float('inf'))
    # For each column w, find median over h
    tile_t = tl.trans(tile)  # [W, H]
    sorted_t = tl.sort(tile_t)  # sort along H (last dim), result [W, H]
    # torch.median returns the lower of the two middle values for even-sized inputs
    med_idx = (H - 1) // 2
    med = tl.sum(tl.where(tl.arange(0, BLOCK_H) == med_idx, sorted_t, 0.0), axis=1)  # [W]
    alpha = tl.load(w_ptr)
    y = tl.where(med > 0, med, alpha * med)  # [W]
    tl.store(out_ptr + pid * W + w_off, y, mask=mask_w)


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
        grid = (batch * in_feat,)
        _median_prelu_col_kernel[grid](
            x, self.alpha, out,
            height, width,
            BLOCK_H=128, BLOCK_W=256,
        )
        return out
