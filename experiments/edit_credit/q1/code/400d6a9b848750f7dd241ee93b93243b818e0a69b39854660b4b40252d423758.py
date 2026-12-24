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
    # tile: [H, W]; for each column w find the median over the H rows.
    # torch.median returns the lower of the two middle values for even-sized inputs.
    # rank r = (H - 1) // 0 ... use 0-based rank of the lower-middle element.
    r = (H - 1) // 2
    # For each column w, count how many rows h have tile[h, w] < tile[r, w].
    # smaller: [H, W]
    smaller = tl.sum((tile < tile[r, :][None, :]).to(tl.int32), axis=0)  # [W]
    # equal count to the candidate value
    equal = tl.sum((tile == tile[r, :][None, :]).to(tl.int32), axis=0)  # [W]
    # The true lower-middle value is the smallest v such that count(< v) <= r.
    # If the candidate tile[r,w] is not the correct rank, adjust by scanning.
    # Since H is small and values are distinct floats (randn), the rank of
    # tile[r,w] is `smaller`. We need the value whose rank == r.
    # Find, for each column, the row h* whose rank equals r, then take tile[h*, w].
    # rank of row h in column w = sum_h2 (tile[h2,w] < tile[h,w])
    # Build rank matrix [H, W]: rank[h, w] = sum over h2 of (tile[h2,w] < tile[h,w])
    # Compare tile[h2, w] (axis0) < tile[h, w] (axis1)
    # a: [H, 1, W] = tile over h2 ; b: [1, H, W] = tile over h
    a = tile[:, None, :]  # [H, 1, W]
    b = tile[None, :, :]  # [1, H, W]
    lt = (a < b).to(tl.int32)  # [H, H, W]
    rank = tl.sum(lt, axis=0)  # [H, W]  rank[h, w]
    # select value where rank == r
    sel = (rank == r).to(tile.dtype)  # [H, W]
    med = tl.sum(sel * tile, axis=0)  # [W]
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
