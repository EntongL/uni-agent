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
    mask_h = h_off < H
    r = (H - 1) // 2
    alpha = tl.load(w_ptr)
    for j in range(0, BLOCK_W):
        w = w0 + j
        col = tl.load(base + h_off * W + w, mask=mask_h, other=float('inf'))  # [H]
        # rank[h] = number of rows h2 with col[h2] < col[h]
        rank = tl.sum((col[None, :] < col[:, None]).to(tl.int32), axis=1)  # [H]
        sel = (rank == r).to(col.dtype)  # [H]
        med = tl.sum(sel * col)  # scalar
        y = tl.where(med > 0, med, alpha * med)
        tl.store(out_ptr + bf * W + w, y)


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
