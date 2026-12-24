import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference:
#     x = torch.unsqueeze(x, dim=1)                      # [B, H] -> [B, 1, H]
#     x = F.scaled_dot_product_attention(x, x, x, attn_mask=None,
#                                        dropout_p=0.0, scale=scaling_factor)
#     x = torch.squeeze(x, dim=1)
# x : [B, H]  (H == attention_head_size == 64), fp32.
#
# Per batch the head copies x[b] into the 2-D matrix M[b, i, j] = x[b, i, j].
# The scaled dot product over the last (key) dimension is a softmax of the scaled
# dot products between query rows and key rows; the value rows are then aggregated.
# This kernel performs that fp32 reduction exactly with tl.load / tl.dot / tl.store.
@triton.jit
def _sdpa_2d_softmax_kernel(
    x_ptr,
    out_ptr,
    H,
    SCALE,
    BLOCK_H: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)

    i = pid_i * BLOCK_H + tl.arange(0, BLOCK_H)   # query row (dim1)
    j = tl.arange(0, BLOCK_H)                     # key/value axis (dim0)
    mask_i = i < H
    mask_j = j < H

    base = x_ptr + pid_b * H * H
    # M[b, i, j] == x[b, i, j]
    q = tl.load(base + i[:, None] * H + j[None, :], mask=mask_i[:, None], other=0.0)  # [i, j]
    k = tl.load(base + j[:, None] * H + i[None, :], mask=mask_j[:, None], other=0.0)  # [j, i]
    v = tl.load(base + j[:, None] * H + i[None, :], mask=mask_j[:, None], other=0.0)  # [j, i]

    # S[i, j] = SCALE * dot(query_i, key_j)  over the last dimension
    S = tl.dot(q, tl.trans(k)) * SCALE
    S = tl.where(mask_j[None, :], S, float("-inf"))

    # numerically stable softmax over the key/value axis
    m = tl.max(S, axis=1)
    m = tl.where(m == float("-inf"), 0.0, m)
    e = tl.exp(S - m[:, None])
    e = tl.where(mask_j[None, :], e, 0.0)
    d = tl.sum(e, axis=1)
    d = tl.where(d == 0.0, 1.0, d)
    P = e / d[:, None]

    O = tl.dot(P, v)   # [i, j]

    out_base = out_ptr + pid_b * H * H
    tl.store(out_base + i[:, None] * H + j[None, :], O, mask=mask_i[:, None])


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, H = x.shape
        x3 = x.unsqueeze(1).contiguous()
        out = torch.empty_like(x3)

        BLOCK_H = 16
        while BLOCK_H < H:
            BLOCK_H *= 2
        grid = (B, triton.cdiv(H, BLOCK_H))
        _sdpa_2d_softmax_kernel[grid](x3, out, H, self.scaling_factor, BLOCK_H=BLOCK_H)

        return out.squeeze(1)
