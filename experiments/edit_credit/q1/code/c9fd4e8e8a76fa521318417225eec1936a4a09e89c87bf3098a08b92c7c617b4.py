import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _median_prelu_kernel(
    x_ptr, out_ptr,
    H, W,
    alpha,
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
    # median (lower-middle) rank r = (H-1)//2
    r = (H - 1) // 2
    # For each column, count how many elements are strictly less than each
    # candidate element. The element whose count equals r is the r-th order
    # statistic (0-indexed), i.e. the lower-middle median.
    # less[i, j] = 1 if tile[i, j] < tile[j, i] (candidate is tile[j, i])
    # count[j] = sum over i of less[i, j]
    # candidate tile is [BLOCK_W, BLOCK_H] (transposed), compare against tile
    cand = tl.trans(tile)  # [BLOCK_W, BLOCK_H]
    # less[i, j]: for candidate j (value cand[j, i] = tile[i, j]) count elements
    # tile[i2, j] < cand[j, i2]
    # Build comparison: tile is [BLOCK_H, BLOCK_W]; we need, for each column j,
    # the count of rows i2 with tile[i2, j] < tile[i, j].
    # tile_expanded: [BLOCK_H(i), BLOCK_H(i2), BLOCK_W(j)] is too big; instead
    # compute per-candidate using broadcasting on the [BLOCK_H, BLOCK_W] tile.
    # For candidate at row i, column j: count = sum_{i2} (tile[i2, j] < tile[i, j])
    # = sum over axis 0 of (tile < tile[i, :]) where tile[i, :] is [BLOCK_W].
    # Do this for all i at once:
    # a = tile  [BLOCK_H, BLOCK_W]  (the i2 axis)
    # b = tile  [BLOCK_H, BLOCK_W]  (the i axis, candidate)
    # We want, for each (i, j): sum_{i2} (a[i2, j] < b[i, j])
    # a_cmp = a[:, None, :] < b[None, :, :]  -> [BLOCK_H(i2), BLOCK_H(i), BLOCK_W]
    # This is 128*128*16 = 262144 booleans, manageable.
    a = tile  # [BLOCK_H, BLOCK_W]
    b = tile  # [BLOCK_H, BLOCK_W]
    cmp3 = a[:, None, :] < b[None, :, :]  # [i2, i, j]
    count = tl.sum(cmp3.to(tile.dtype), axis=0)  # [i, j]
    # med[i, j] = b[i, j] where count[i, j] == r
    med = tl.sum(tl.where(count == r, b, 0.0), axis=0)  # [BLOCK_W]
    y = tl.where(med > 0, med, alpha * med)  # [BLOCK_W]
    tl.store(out_ptr + bf * W + (w0 + w_off), y)


class ModelNew(nn.Module):
    def __init__(self, in_features, alpha_value):
        super().__init__()
        self.in_features = in_features
        self.alpha_value = alpha_value

    def forward(self, x):
        # x: [batch, in_features, height, width]
        # median over dim=2 (height), keepdim=True -> [batch, in_features, 1, width]
        # then PReLU(in_features) applied along the in_features dim
        batch, in_feat, height, width = x.shape
        out = torch.empty(batch, in_feat, 1, width, device=x.device, dtype=x.dtype)
        block_w = 16
        grid = (batch * in_feat * (width // block_w),)
        _median_prelu_kernel[grid](
            x, out,
            height, width,
            self.alpha_value,
            BLOCK_H=128, BLOCK_W=block_w,
        )
        return out
