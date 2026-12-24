import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _self_attn_kernel(x_ptr, out_ptr, scale, H, BLOCK_H: tl.constexpr):
    b = tl.program_id(0)
    i = tl.program_id(1)

    offs_h = tl.arange(0, BLOCK_H)
    h_mask = offs_h < H

    xrow = tl.load(x_ptr + b * H + offs_h, mask=h_mask, other=0.0)  # [BLOCK_H]
    xk = xrow[None, :]                                              # [1, BLOCK_H]
    xi = tl.load(x_ptr + b * H + i * H + offs_h, mask=h_mask, other=0.0)  # [BLOCK_H]
    xt = xi[:, None]                                                # [BLOCK_H, 1]

    scores = tl.dot(xt, xk) * scale  # [BLOCK_H, BLOCK_H]; scores[p, j] = scale * dot(x[p], x[j])

    neg_inf = tl.full((), float('-inf'), dtype=tl.float32)
    s_row = tl.where(h_mask[None, :], scores, neg_inf)  # mask over j
    m = tl.max(s_row, axis=1)                           # [BLOCK_H]
    e = tl.exp(s_row - m[:, None])
    e = tl.where(h_mask[None, :], e, 0.0)
    Z = tl.sum(e, axis=1)                               # [BLOCK_H]

    # out[p] = sum_j exp(scores[p, j] - m[p]) / Z[p] * x[j]
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for j in tl.range(0, H):
        xv = tl.load(x_ptr + b * H + j)
        w_ij = tl.exp(scores[:, j] - m) / Z             # [BLOCK_H] scalar in j
        acc += w_ij * xv

    sel = (offs_h == i).to(tl.float32)
    o = acc * sel
    tl.store(out_ptr + b * H + i * H + offs_h, o, mask=h_mask)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, H = x.shape
        out = torch.empty_like(x)
        BLOCK_H = max(16, triton.next_power_of_2(H))
        _self_attn_kernel[(B, H)](x, out, self.scaling_factor, H, BLOCK_H=BLOCK_H)
        return out
