import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_self_attn_kernel(x_ptr, out_ptr, scale, H, BH: tl.constexpr):
    # Full self-attention with Q = K = V = x[b] (single KV head, the dim-1 batch
    # added by torch.unsqueeze) and no mask.
    #
    # score[i, j] = scale * dot(x[b, i], x[b, j]) is a SYMMETRIC matrix whose
    # row i and column i are both equal to the outer-product vector (x_i . x_j)
    # over j.  Hence the softmax of row i is the SAME vector as the softmax of
    # column i; call it u.  u[i] = exp(scale*|x_i|^2 - M) / Z, M = max_j
    # scale*|x_j|^2, Z = sum_j exp(scale*|x_j|^2 - M).
    #
    # out_i = sum_j softmax(i, j) * x_j = sum_j u[j] * x_j.
    #
    # Every program loads x[b] (BH x BH), computes the shared u and the shared
    # sum vector O[h] = sum_j u[j] * x[b, j, h] (a single [BH] vector), then
    # extracts its own row i via a 1-D gather mask.  No tensor indexing by a
    # scalar, no host-side max, no -inf lanes.
    b = tl.program_id(0)
    i = tl.program_id(1)

    offs = tl.arange(0, BH)
    mask = offs < H
    neg = tl.full((), float('-inf'), dtype=tl.float32)

    # X[r, c] = x[b, r, c]; masked lanes -> 0.  X * X is elementwise dot(x_r, x_c).
    X = tl.load(x_ptr + b * H + offs[:, None] * H + offs[None, :],
                mask=mask[:, None] & mask[None, :], other=0.0)  # [BH, BH]
    X = tl.where(mask[None, :], X, 0.0)

    # S[r, c] = scale * dot(x_r, x_c), masked to -inf on invalid lanes.
    S = (X * X) * scale                       # [BH, BH]
    S = tl.where(mask[:, None] & mask[None, :], S, neg)

    # u[r] = softmax of the shared row/column r.
    M = tl.max(S, axis=1)                     # [BH]
    u = tl.exp(S - M[:, None])                # [BH, BH]
    u = tl.where(mask[:, None] & mask[None, :], u, 0.0)
    Z = tl.sum(u, axis=1)                     # [BH]
    u = u / Z[:, None]                        # [BH, BH]

    # O[c] = sum_r u[r, c] * x[b, r, c]; a single [BH] vector (no 3-D, no [i,:]).
    O = tl.sum(u * X, axis=0)                 # [BH]

    sel = (offs == i).to(tl.float32)          # 1-D gather mask for row i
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
