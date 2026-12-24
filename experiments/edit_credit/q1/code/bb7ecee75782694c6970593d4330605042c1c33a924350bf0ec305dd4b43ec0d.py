import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_self_attn_kernel(X, Out, scaling_factor,
                           D: tl.constexpr,
                           SEQ: tl.constexpr,
                           EVEN_D: tl.constexpr):
    """F.scaled_dot_product_attention(query = key = value = x, scale = scaling_factor).

    x has shape (B, D); here SEQ (number of keys) == D (head dim). Each output row
    (query x_i) attends over the seq of keys x_j (j in 0..SEQ-1):
        scores[j] = scaling_factor * (x_i . x_j)
        out[i][d] = sum_j softmax_j(scores) * x_j[d]
    A single vector over d (tl.arange(0, D), D a power of two here) with an
    explicit per-key loop; the mask is always true when EVEN_D.
    """
    pid_i = tl.program_id(0)

    obase = Out + pid_i * D
    d_off = tl.arange(0, D)
    d_mask = d_off < D

    if EVEN_D:
        q_vec = tl.load(X + pid_i * D + d_off)       # query row x_i
    else:
        q_vec = tl.load(X + pid_i * D + d_off, mask=d_mask, other=0.0)

    m_i = tl.full((), float('-inf'), tl.float32)
    l_i = tl.zeros((), tl.float32)
    out_vec = tl.zeros((D,), tl.float32)

    for j in range(SEQ):
        if EVEN_D:
            k_j = tl.load(X + j * D + d_off)         # key row x_j
            v_j = tl.load(X + j * D + d_off)         # value row x_j (== key)
        else:
            k_j = tl.load(X + j * D + d_off, mask=d_mask, other=0.0)
            v_j = tl.load(X + j * D + d_off, mask=d_mask, other=0.0)
        s_j = tl.sum(q_vec * k_j) * scaling_factor   # scalar score for key j
        m_new = tl.maximum(m_i, s_j)
        l_i = l_i * tl.exp(m_i - m_new) + tl.exp(s_j - m_new)
        m_i = m_new
        out_vec = out_vec * tl.exp(m_i - m_new) + tl.exp(s_j - m_new) * v_j

    inv = 1.0 / l_i
    out_vec = out_vec * inv
    if EVEN_D:
        tl.store(obase + d_off, out_vec)
    else:
        tl.store(obase + d_off, out_vec, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, D = x.shape
        x = x.contiguous()
        out = torch.empty((B, D), device=x.device, dtype=x.dtype)
        EVEN_D = (D % 16 == 0)
        grid = (B,)
        _sdpa_self_attn_kernel[grid](x, out, self.scaling_factor,
                                     D=D, SEQ=D,
                                     EVEN_D=EVEN_D)
        return out
