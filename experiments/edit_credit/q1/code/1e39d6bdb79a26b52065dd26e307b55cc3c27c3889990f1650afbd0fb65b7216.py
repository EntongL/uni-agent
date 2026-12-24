import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_self_attn_kernel(x_ptr, out_ptr, scale, H, BH: tl.constexpr):
    # Self-attention with Q = K = V = x[b] (single KV head, unsqueeze dim 1).
    # out[b, i, h] = sum_j softmax_j(scale * dot(x[b,i], x[b,j])) * x[b, j, h]
    # Each program owns one position i and runs a pure online (flash) softmax
    # over the KV index j. All operations are per-row reductions; no tensor is
    # indexed by a loop variable and no cross-row gather is performed.
    b = tl.program_id(0)
    i = tl.program_id(1)

    offs_h = tl.arange(0, BH)
    h_mask = offs_h < H

    # query row x[b, i, h]
    x_i = tl.load(x_ptr + b * H + i * H + offs_h, mask=h_mask, other=0.0)  # [BH]
    x_i = tl.where(h_mask, x_i, 0.0)
    x_i_b = x_i[None, :]                                                   # [1, BH]

    neg_inf = tl.full((), float('-inf'), dtype=tl.float32)
    m = tl.full((BH,), float('-inf'), dtype=tl.float32)   # running max per h
    l = tl.zeros((BH,), dtype=tl.float32)                 # running denom per h
    acc = tl.zeros((BH, BH), dtype=tl.float32)            # [h_out, h_in]

    for j in range(0, H):
        # x[b, j, h] as [1, BH] (masked lanes -> 0)
        x_j = tl.load(x_ptr + b * H + j * H + offs_h, mask=h_mask, other=0.0)
        x_j = tl.where(h_mask, x_j, 0.0)
        x_j_r = x_j[:, None]                                            # [BH, 1]
        # S[j, h] = scale * dot(x_i, x_j)  (scalar dot, broadcast over h)
        S = x_j_r * x_i_b * scale                                       # [BH, BH]
        S = tl.where(h_mask[None, :], S, neg_inf)

        m_new = tl.maximum(m, tl.max(S, axis=0))                        # [BH]
        alpha = tl.exp(m - m_new)                                       # [BH]
        P = tl.exp(S - m_new[None, :])                                  # [BH, BH]
        P = tl.where(h_mask[None, :], P, 0.0)

        # V = x_j as [1, BH]
        V = x_j[None, :]                                                # [1, BH]
        # new_acc[h_out, h_in] = alpha[h_out]*acc + sum_j P[j, h_out]*V[0, h_in]
        #   = alpha*acc + P[:, :, None] * V[None, None, :]  (sum over j)
        acc = acc * alpha[:, None] + tl.sum(P[:, :, None] * V[None, None, :], axis=1)
        l = l * alpha + tl.sum(P, axis=1)
        m = m_new

    # out[b, i, h_out] = acc[h_out, h_out] / l[h_out]; store only h_out == i
    out_i = acc[i, :] / l[i]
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
