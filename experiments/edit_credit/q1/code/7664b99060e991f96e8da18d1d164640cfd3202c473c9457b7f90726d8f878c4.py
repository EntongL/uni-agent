import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_kernel(QKV, Out, scaling_factor,
                     D: tl.constexpr,
                     SEQ: tl.constexpr,
                     EVEN_D: tl.constexpr,
                     EVEN_SEQ: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_q = tl.program_id(1)

    base = QKV + pid_b * (3 * D)

    d_off = tl.arange(0, D)
    d_mask = d_off < D

    if EVEN_D:
        q_vec = tl.load(base + pid_q * D + d_off)
        k_vec = tl.load(base + D + pid_q * D + d_off)
        v_vec = tl.load(base + 2 * D + pid_q * D + d_off)
    else:
        q_vec = tl.load(base + pid_q * D + d_off, mask=d_mask, other=0.0)
        k_vec = tl.load(base + D + pid_q * D + d_off, mask=d_mask, other=0.0)
        v_vec = tl.load(base + 2 * D + pid_q * D + d_off, mask=d_mask, other=0.0)

    q2d = q_vec[None, :]  # (1, D)
    k2d = k_vec[:, None]  # (D, 1)
    scores = tl.sum(q2d * k2d, axis=1)  # (SEQ,)

    if EVEN_SEQ:
        m_i = tl.max(scores)
    else:
        s_mask = tl.arange(0, SEQ) < SEQ
        m_i = tl.max(tl.where(s_mask, scores, float('-inf')))

    p = tl.exp(scores - m_i) * scaling_factor

    if EVEN_SEQ:
        l_i = tl.sum(p)
    else:
        l_i = tl.sum(tl.where(tl.arange(0, SEQ) < SEQ, p, 0.0))

    p = p / l_i

    if EVEN_SEQ:
        out_vec = tl.sum(p[:, None] * v_vec[:, None, :], axis=0)
    else:
        s2 = tl.arange(0, SEQ)
        pmask = (s2 < SEQ)[:, None]
        v = tl.load(base + 2 * D + s2[:, None] * D + d_off[None, :],
                    mask=pmask & d_mask[None, :], other=0.0)
        out_vec = tl.sum(p[:, None] * v, axis=0)

    tl.store(Out + pid_b * D + pid_q * D + d_off, out_vec, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, D = x.shape
        x = x.contiguous()

        qkv = torch.empty((B, 3, D), device=x.device, dtype=x.dtype)
        qkv[:, 0, :].copy_(x)
        qkv[:, 1, :].copy_(x)
        qkv[:, 2, :].copy_(x)

        out = torch.empty((B, D), device=x.device, dtype=x.dtype)

        EVEN_D = (D % 16 == 0)
        EVEN_SEQ = (D % 16 == 0)

        grid = (B, D)
        _attn_fwd_kernel[grid](qkv, out, self.scaling_factor,
                               D=D, SEQ=D,
                               EVEN_D=EVEN_D, EVEN_SEQ=EVEN_SEQ)
        return out
