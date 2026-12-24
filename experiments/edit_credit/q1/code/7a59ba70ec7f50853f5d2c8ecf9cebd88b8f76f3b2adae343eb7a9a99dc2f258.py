import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_self_kernel(X, OUT,
                      scale,
                      H,  # attention head size D
                      BLOCK_H: tl.constexpr,
                      BLOCK_D: tl.constexpr):
    # each program handles one row i
    row = tl.program_id(0)

    base = X + row * H
    offs = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)

    # load the query row: [BLOCK_H]
    q = tl.load(base + offs, mask=offs < H, other=0.0)

    # loop over key/value rows
    m_i = tl.full((BLOCK_H,), float("-inf"), tl.float32)
    l_i = tl.zeros((BLOCK_H,), tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_D), tl.float32)

    for k in range(0, H):
        kv = tl.load(base + k * H + offs_d, mask=offs_d < H, other=0.0)  # [BLOCK_D]
        # s = scale * q[kv]
        s = scale * (q * kv)  # [BLOCK_H]
        v = q * kv            # [BLOCK_H]  value row (V == K)
        m_new = tl.maximum(m_i, s)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        l_i = l_i * alpha + tl.sum(p, 0)
        acc = acc * alpha[:, None] + p[:, None] * v[None, :]
        m_i = m_new

    out = acc / l_i[:, None]
    tl.store(OUT + row * H + offs_d, out, mask=offs_d < H)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        H = self.attention_head_size
        out = torch.empty_like(x)

        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_D = triton.next_power_of_2(H)

        _sdpa_self_kernel[(B,)](
            x, out,
            self.scaling_factor,
            H,
            BLOCK_H=BLOCK_H,
            BLOCK_D=BLOCK_D,
        )
        return out
