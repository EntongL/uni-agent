import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_self_attn_kernel(X, OUT,
                           B, H,
                           scale,
                           BLOCK: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_b = tl.program_id(1)

    base = (pid_b * H + pid_r) * H
    offs = tl.arange(0, BLOCK)

    # Query token row (1D contiguous load).
    q = tl.load(X + base + offs)

    m_i = tl.full((), float('-inf'), tl.float32)
    l_i = tl.zeros((), tl.float32)
    acc = tl.zeros([BLOCK], tl.float32)

    # Iterate over key/value tokens; every op is a 1D contiguous load + 1D reduction.
    for j in range(H):
        v = tl.load(X + (pid_b * H + j) * H + offs)  # 1D [BLOCK]
        s = tl.sum(q * v) * scale                     # 1D dot -> scalar
        m_new = tl.maximum(m_i, s)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        l_i = l_i * alpha + p
        acc = acc * alpha + p * v                     # 1D [BLOCK]
        m_i = m_new

    acc = acc / l_i
    tl.store(OUT + base + offs, acc)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, H = x.shape
        out = torch.empty_like(x)
        BLOCK = 128
        grid = (H, B)
        _sdpa_self_attn_kernel[grid](
            x, out, B, H, self.scaling_factor,
            BLOCK=BLOCK,
        )
        return out
