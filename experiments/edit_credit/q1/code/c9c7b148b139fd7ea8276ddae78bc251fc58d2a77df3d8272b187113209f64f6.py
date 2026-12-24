import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_self_attn_kernel(x_ptr, out_ptr, scale, H, BH: tl.constexpr):
    # Scaled dot-product self-attention with Q = K = V = x[b] (single KV head,
    # the dim-1 batch from torch.unsqueeze). out[b, i, h] =
    #   sum_j softmax_j(scale * dot(x[b,i], x[b,j])) * x[b, j, h].
    # Each program owns one position i and computes its whole softmax row at
    # once with only 1-D vector ops (no tl.dot, no tensor indexing, no host max).
    b = tl.program_id(0)
    i = tl.program_id(1)

    offs_h = tl.arange(0, BH)
    h_mask = offs_h < H
    neg_inf = tl.full((), float('-inf'), dtype=tl.float32)

    # full row x[b] as [BH, BH]; rows[j] = x[b, j] (masked lanes -> 0)
    X = tl.load(x_ptr + b * H + offs_h[:, None] * H + offs_h[None, :],
                mask=h_mask[:, None] & h_mask[None, :], other=0.0)  # [BH, BH]
    X = tl.where(h_mask[None, :], X, 0.0)

    x_i = tl.load(x_ptr + b * H + i * H + offs_h, mask=h_mask, other=0.0)  # [BH]
    x_i = tl.where(h_mask, x_i, 0.0)

    # scores[j, h] = scale * dot(x_i, x_j); mask invalid j -> -inf
    S = X * x_i[None, :] * scale                    # [BH, BH]
    S = tl.where(h_mask[:, None], S, neg_inf)       # [BH, BH]

    m = tl.max(S, axis=1)                           # [BH] (over j)
    e = tl.exp(S - m[:, None])                      # [BH, BH]
    e = tl.where(h_mask[:, None], e, 0.0)
    z = tl.sum(e, axis=1)                           # [BH]

    # O[h_out, h_in] = sum_j e[j, h_out] * x[j, h_in]
    O = tl.sum(e[:, :, None] * X[None, :, :], axis=1)  # [BH, BH]
    out_i = O[i, :] / z[i]                          # [BH]

    sel = (offs_h == i).to(tl.float32)
    tl.store(out_ptr + b * H + i * H + offs_h, out_i * sel, mask=h_mask)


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
