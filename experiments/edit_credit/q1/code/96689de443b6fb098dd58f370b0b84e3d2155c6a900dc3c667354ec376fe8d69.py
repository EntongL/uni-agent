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

    xi = tl.load(x_ptr + b * H + i * H + offs_h, mask=h_mask, other=0.0)
    xk = tl.load(x_ptr + b * H + offs_h, mask=h_mask, other=0.0)
    xk_t = tl.trans(xk)  # [BLOCK_H, BLOCK_H]

    scores = tl.dot(xi, xk_t) * scale  # [BLOCK_H, BLOCK_H], score[i, j]

    neg_inf = tl.full((), float('-inf'), dtype=tl.float32)
    s_row = tl.where(h_mask[None, :], scores, neg_inf)  # mask over j
    m = tl.max(s_row, axis=1)  # [BLOCK_H]
    e = tl.exp(s_row - m[:, None])
    e = tl.where(h_mask[None, :], e, 0.0)
    Z = tl.sum(e, axis=1)  # [BLOCK_H]

    # output[i] = sum_j e[i, j] / Z[i] * x[j]
    w = e / Z[:, None]
    xval = tl.load(x_ptr + b * H + offs_h, mask=h_mask, other=0.0)  # [BLOCK_H]
    o = tl.sum(w * xval[None, :], axis=1)  # [BLOCK_H]

    o = tl.where(offs_h == i, o, 0.0)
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
