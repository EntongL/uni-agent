import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_kernel(Q, K, V, OUT, H, scale, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    # grid = (B, M) : one program computes one query row out[b, r, :]
    # Q = K = V = x, shape (B, 1, N, D);  N = H = D = attention_head_size.
    # scores[r, n] = scale * dot(q_r, k_n);  P = softmax(scores, dim=n)
    # out_r[d] = sum_n P[r, n] * V[n, d]
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)

    base = pid_b * H * H  # row-major offset of batch b
    q = tl.load(Q + base + offs_m[:, None] * H + offs_d[None, :], mask=(offs_m < H)[:, None], other=0.0)

    m_i = tl.full([BLOCK_M], float('-inf'), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)

    for start_n in range(0, H, BLOCK_N):
        n_idx = start_n + offs_n
        k = tl.load(K + base + n_idx[:, None] * H + offs_d[None, :], mask=(n_idx < H)[:, None], other=0.0)
        v = tl.load(V + base + n_idx[:, None] * H + offs_d[None, :], mask=(n_idx < H)[:, None], other=0.0)

        # scores[M, N] = scale * q @ k^T
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where((n_idx < H)[None, :], s, float('-inf'))

        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p, v)
        m_i = m_new

    out = acc / l_i[:, None]
    tl.store(OUT + base + offs_m[:, None] * H + offs_d[None, :], out, mask=(offs_m < H)[:, None])


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, H = x.shape
        out = torch.empty_like(x)
        BLOCK_M = min(triton.next_power_of_2(H), 128)
        BLOCK_N = min(triton.next_power_of_2(H), 128)
        BLOCK_D = triton.next_power_of_2(H)
        grid = (B, triton.cdiv(H, BLOCK_M))
        _sdpa_kernel[grid](x, x, x, out, H, self.scaling_factor,
                           BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D)
        return out
