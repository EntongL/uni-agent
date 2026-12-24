import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_self_attn_kernel(X, OUT, B, H, scale, BLOCK: tl.constexpr):
    # grid = (H, B): one program computes one output row out[b, r, :].
    # Math (reference): S[n] = scale * dot(x[r], x[n]);  P = softmax(S);
    # out[r][f] = sum_n P[n] * x[n][f].  Q = K = V = x, dropout 0, scale = scaling_factor.
    pid_r = tl.program_id(0)
    pid_b = tl.program_id(1)

    offs = tl.arange(0, BLOCK)
    in_b = offs < H

    # Query row x[r, :] (1D contiguous load).
    q = tl.load(X + (pid_b * H + pid_r) * H + offs, mask=in_b, other=0.0)

    m_i = tl.full((), float('-inf'), tl.float32)
    l_i = tl.zeros((), tl.float32)
    acc = tl.zeros([BLOCK], tl.float32)

    # Iterate key/value tokens.  Each score is a 1D dot tl.sum(q * x_j).
    for j in range(H):
        xj = tl.load(X + (pid_b * H + j) * H + offs, mask=in_b, other=0.0)
        s = tl.sum(q * xj) * scale
        m_new = tl.maximum(m_i, s)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        l_i = l_i * alpha + p
        acc = acc * alpha + p * xj
        m_i = m_new

    out = acc / l_i
    tl.store(OUT + (pid_b * H + pid_r) * H + offs, out, mask=in_b)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, H = x.shape
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(H)
        grid = (H, B)
        _sdpa_self_attn_kernel[grid](x, out, B, H, self.scaling_factor, BLOCK=BLOCK)
        return out
