import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_attention_kernel(X, OUT, H, scale,
                           BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    # grid = (B, H) : one program computes one query row out[b, r, :].
    # Faithful Triton mirror of the reference op sequence
    #   x -> unsqueeze(1) -> F.scaled_dot_product_attention(Q=K=V, dropout 0, scale) -> squeeze(1)
    # For this reference attention_head_size == seq_len == head_dim == H and num_heads == 1.
    #   S[r, n] = scale * sum_d x[b, r, d] * x[b, n, d]
    #   P[r, n] = softmax over n of S
    #   out[b, r, d] = sum_n P[r, n] * x[b, n, d]
    pid_b = tl.program_id(0)
    pid_r = tl.program_id(1)

    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)
    base = pid_b * H * H
    in_b = offs_d < H

    q = tl.load(X + base + pid_r * H + offs_d, mask=in_b, other=0.0)

    m_i = float('-inf')
    l_i = 0.0
    acc = tl.zeros([BLOCK_D], tl.float32)

    for n0 in range(0, H, BLOCK_N):
        n_idx = n0 + offs_n
        in_n = n_idx < H
        xj = tl.load(X + base + n_idx[:, None] * H + offs_d[None, :],
                     mask=in_n[:, None] & in_b[None, :], other=0.0)
        s = tl.sum(q[None, :] * xj, axis=1) * scale
        s = tl.where(in_n, s, float('-inf'))
        m_new = tl.maximum(m_i, tl.max(s, 0))
        p = tl.exp(s - m_new)
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 0)
        acc = acc * alpha + tl.sum(p[:, None] * xj, axis=0)
        m_i = m_new

    out = acc / l_i
    tl.store(OUT + base + pid_r * H + offs_d, out, mask=in_b)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        # x: (B, H)  ->  unsqueeze(1) -> (B, 1, H, H)  ->  attention  ->  squeeze(1) -> (B, H)
        # The head dim equals the sequence length here (H == attention_head_size), so the
        # (B, 1, H, H) tensor is contiguous and row b is x[b] reshaped to (H, H).
        x = x.contiguous()
        B, H = x.shape
        out = torch.empty_like(x)
        BLOCK_N = min(triton.next_power_of_2(H), 64)
        BLOCK_D = triton.next_power_of_2(H)
        grid = (B, H)
        _sdpa_attention_kernel[grid](x, out, H, self.scaling_factor,
                                     BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D)
        return out
