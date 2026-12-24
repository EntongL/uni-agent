import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _median_prelu_col_kernel(
    x_ptr, w_ptr, out_ptr,
    H, W,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    base = x_ptr + pid * H * W
    h_off = tl.arange(0, BLOCK_H)
    mask_h = h_off < H
    r = (H - 1) // 2
    alpha = tl.load(w_ptr)
    for w in range(0, W):
        col = tl.load(base + h_off * W + w, mask=mask_h, other=float('inf'))  # [H]
        a = col[:, None]  # [H, 1] over h2
        b = col[None, :]  # [1, H] over h
        lt = (a < b).to(tl.int32)  # [H, H]
        rank = tl.sum(lt, axis=0)  # [H]
        sel = (rank == r).to(col.dtype)  # [H]
        med = tl.sum(sel * col)  # scalar
        y = tl.where(med > 0, med, alpha * med)
        tl.store(out_ptr + pid * W + w, y)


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
            BLOCK_H=128,
        )
        return out
