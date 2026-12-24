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
    w_off = tl.arange(0, BLOCK_W)
    r = (H - 1) // 2
    alpha = tl.load(w_ptr)
    # global rank per column: number of all H rows smaller than this row's value
    rank = tl.zeros((BLOCK_W,), dtype=tl.int32)
    for hb in range(0, H, BLOCK_H):
        h_off = hb + tl.arange(0, BLOCK_H)
        mask_h = h_off < H
        tile = tl.load(base + h_off[:, None] * W + (w0 + w_off)[None, :],
                       mask=mask_h[:, None], other=float('inf'))  # [BLOCK_H, BLOCK_W]
        # within-block rank: for each row h, count rows h2 in this block with tile[h2] < tile[h]
        lt = (tile[None, :, :] < tile[:, None, :]).to(tl.int32)  # [BLOCK_H, BLOCK_H, BLOCK_W]
        within = tl.sum(lt, axis=1)  # [BLOCK_H, BLOCK_W]
        # for each row h, count rows in all previous blocks smaller than tile[h]
        prev = tl.sum((tile < rank[:, None]).to(tl.int32), axis=0)  # [BLOCK_H, BLOCK_W]
        rank = within + prev  # [BLOCK_H, BLOCK_W]
        # keep only the last block's rows (they span the full H range)
        last = (hb + BLOCK_H >= H)
        if last:
            # select the row whose global rank == r for each column
            sel = (rank == r).to(tile.dtype)  # [BLOCK_H, BLOCK_W]
            med = tl.sum(sel * tile, axis=0)  # [BLOCK_W]
            y = tl.where(med > 0, med, alpha * med)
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
        block_h = 32
        block_w = 16
        grid = (batch * in_feat * (width // block_w),)
        _median_prelu_kernel[grid](
            x, self.alpha, out,
            height, width,
            BLOCK_H=block_h, BLOCK_W=block_w,
        )
        return out
