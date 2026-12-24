import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_self_attn_kernel(X, OUT,
                           B, H,
                           scale,
                           BLOCK_M: tl.constexpr,
                           BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    in_m = offs_m < H
    in_n = offs_n < H

    # q: [BLOCK_M, BLOCK_N]  rows = query tokens (offs_m), cols = feature (offs_n)
    q = tl.load(X + (pid_b * H + offs_m[:, None]) * H + offs_n[None, :],
                mask=in_m[:, None] & in_n[None, :], other=0.0)

    m_i = tl.full([BLOCK_M], float('-inf'), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)

    for start in range(0, H, BLOCK_N):
        offs_j = start + offs_n
        in_j = offs_j < H
        # k: [BLOCK_N, BLOCK_N]  rows = key tokens (offs_j), cols = feature (offs_n)
        k = tl.load(X + (pid_b * H + offs_j[:, None]) * H + offs_n[None, :],
                    mask=in_j[:, None] & in_n[None, :], other=0.0)
        # v: [BLOCK_N, BLOCK_N]  rows = value tokens (offs_j), cols = feature (offs_n)
        v = tl.load(X + (pid_b * H + offs_j[:, None]) * H + offs_n[None, :],
                    mask=in_j[:, None] & in_n[None, :], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where(in_j[None, :], s, float('-inf'))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p, v)
        m_i = m_new

    acc = acc / l_i[:, None]
    tl.store(OUT + (pid_b * H + offs_m[:, None]) * H + offs_n[None, :], acc,
             mask=in_m[:, None] & in_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, H = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(H, BLOCK_M), B)
        _sdpa_self_attn_kernel[grid](
            x, out, B, H, self.scaling_factor,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
