import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_self_attn_kernel(x_ptr, out_ptr, scale, H, BH: tl.constexpr):
    # Each program computes one output position i of one batch row b.
    # With a single KV head and Q = K = V = x[b], the attention output at
    # position i is out_i = sum_j softmax_j(scale * dot(x_i, x_j)) * x_j.
    b = tl.program_id(0)
    i = tl.program_id(1)

    offs_h = tl.arange(0, BH)
    h_mask = offs_h < H
    neg_inf = tl.full((), float('-inf'), dtype=tl.float32)

    # query row x_i (masked lanes zeroed)
    x_i = tl.load(x_ptr + b * H + i * H + offs_h, mask=h_mask, other=0.0)  # [BH]
    x_i = tl.where(h_mask, x_i, 0.0)

    # score_j = scale * dot(x_i, x_j) for every j in [0, H)
    s = tl.zeros((BH,), dtype=tl.float32)
    for j in range(0, H):
        x_j = tl.load(x_ptr + b * H + j * H + offs_h, mask=h_mask, other=0.0)  # [BH]
        s += scale * tl.sum(x_i * x_j, axis=0)

    # softmax over j (masked lanes forced to -inf -> weight 0)
    s = tl.where(h_mask, s, neg_inf)
    m = tl.max(s, axis=0)
    e = tl.exp(s - m)
    e = tl.where(h_mask, e, 0.0)
    z = tl.sum(e, axis=0)

    # out_i = (1 / z) * sum_j e_j * x_j
    acc = tl.zeros((BH,), dtype=tl.float32)
    for j in range(0, H):
        x_j = tl.load(x_ptr + b * H + j * H + offs_h, mask=h_mask, other=0.0)  # [BH]
        acc += e[j] * x_j

    out_i = acc / z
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
