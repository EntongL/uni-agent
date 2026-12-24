import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_self_attn_kernel(x_ptr, out_ptr, scale, H, BH: tl.constexpr):
    # Self-attention with Q = K = V = x[b] (single KV head, the dim-1 batch added
    # by torch.unsqueeze) and no mask.
    #
    # The NPU SDPA backend materializes q/k/v with head_dim LAST: q[k, i, h] =
    # x[b, h, i] (i.e. x[b] transposed).  In that layout
    #   score[i, j] = scale * dot(q[i], k[j]) = scale * dot(x[b, :, i], x[b, :, j])
    #                = scale * (x[b] . x[b])^T[i, j]
    # and
    #   out_i[h] = sum_j softmax_i(score[i, j]) * x[b, j, h].
    #
    # Because Q = K, the score matrix is SYMMETRIC, so its row i and column i are
    # the same vector (scale * (x_i . x_j) over j).  The column-normalized softmax
    # u[j] = exp(scale*|x_j|^2 - M) / Z (M = max_j scale*|x_j|^2, a scalar) is
    # therefore shared by every row.  Hence
    #   out_i = sum_j u[j] * x[b, j, i]  =  (rowsum(u[j, h] * X[j, h]))[i],
    # which is a single [BH] vector reduced over j and gathered at index i with a
    # 1-D mask.  No tensor indexing by a scalar, no host-side max, no -inf lanes.
    b = tl.program_id(0)
    i = tl.program_id(1)

    offs = tl.arange(0, BH)
    mask = offs < H
    neg = tl.full((), float('-inf'), dtype=tl.float32)

    # X[r, c] = x[b, r, c]; masked lanes -> 0.  X * X == (x_r . x_c) elementwise.
    X = tl.load(x_ptr + b * H + offs[:, None] * H + offs[None, :],
                mask=mask[:, None] & mask[None, :], other=0.0)  # [BH, BH]
    X = tl.where(mask[None, :], X, 0.0)

    # S[r, c] = scale * dot(x_r, x_c); masked lanes -> -inf so exp() -> 0.
    S = (X * X) * scale                       # [BH, BH]
    S = tl.where(mask[:, None] & mask[None, :], S, neg)

    # u[j] = exp(scale*|x_j|^2 - M) / Z : shared column-normalized softmax.
    M = tl.max(S)                             # scalar
    u = tl.exp(S - M)                         # [BH, BH]
    u = tl.where(mask[:, None] & mask[None, :], u, 0.0)
    Z = tl.sum(u)                             # scalar
    u = u / Z                                 # [BH, BH]

    # O[i] = sum_j u[j, h] * X[j, h] over j  ==  sum_j u[j] * x[b, j, i].
    O = tl.sum(u * X, axis=0)                 # [BH]

    sel = (offs == i).to(tl.float32)          # 1-D gather mask for index i
    tl.store(out_ptr + b * H + i * H + offs, O * sel, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, H = x.shape
        out = torch.empty_like(x)
        BH = triton.next_power_of_2(H)
        _sdpa_self_attn_kernel[(B, H)](x, out, self.scaling_factor, H, BH=BH)
        return out
