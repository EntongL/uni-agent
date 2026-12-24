import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_self_attn_kernel(X, Out, scaling_factor,
                           D: tl.constexpr,
                           L: tl.constexpr,
                           EVEN_D: tl.constexpr):
    """F.scaled_dot_product_attention(query = key = value = x.unsqueeze(1), scale=...).

    x has shape (B, D).  After unsqueeze(dim=1) the SDPA layout is (N=B, L=1, E=D):
    sequence length L == 1 and embedding/head dim E == D.  For each query row x_i
    the (single) key/value is x_i itself, so:
        scores = scaling_factor * (x_i . x_i)      # length-L vector, here L == 1
        out[i][d] = sum_l softmax(scores)[l] * x_i[l][d]
    Softmax over L=1 is exactly 1, but we compute it generally over the L axis so
    the reduction path matches the reference backend.  A single vector over d
    (tl.arange(0, D), D a power of two here); the mask is always true when EVEN_D.
    """
    pid_i = tl.program_id(0)

    xbase = X + pid_i * D
    obase = Out + pid_i * D
    d_off = tl.arange(0, D)
    d_mask = d_off < D

    if EVEN_D:
        q_vec = tl.load(xbase + d_off)              # query row x_i (D,)
    else:
        q_vec = tl.load(xbase + d_off, mask=d_mask, other=0.0)

    m_i = tl.full((), float('-inf'), tl.float32)
    l_i = tl.zeros((), tl.float32)
    out_vec = tl.zeros((D,), tl.float32)

    for l in range(L):
        if EVEN_D:
            k_l = tl.load(xbase + l * D + d_off)    # key row x_i (D,)
            v_l = tl.load(xbase + l * D + d_off)    # value row x_i (D,)
        else:
            k_l = tl.load(xbase + l * D + d_off, mask=d_mask, other=0.0)
            v_l = tl.load(xbase + l * D + d_off, mask=d_mask, other=0.0)
        s_l = tl.sum(q_vec * k_l) * scaling_factor  # scalar score for key l
        m_new = tl.maximum(m_i, s_l)
        l_i = l_i * tl.exp(m_i - m_new) + tl.exp(s_l - m_new)
        m_i = m_new
        out_vec = out_vec * tl.exp(m_i - m_new) + tl.exp(s_l - m_new) * v_l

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
                                     D=D, L=1,
                                     EVEN_D=EVEN_D)
        return out
