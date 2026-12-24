import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_self_kernel(
    x_ptr,
    out_ptr,
    N,
    scale,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    base = x_ptr + b * N * N
    outb = out_ptr + b * N * N

    offs_i = tl.arange(0, BLOCK_N)
    offs_j = tl.arange(0, BLOCK_N)

    # Self-attention with q = k = v = x (x is unsqueezed to [B, 1, N, N]).
    # fp32 elementwise score = (q @ k^T) * scale  ==  sum_j q[i,j] * x[i,j] * scale.
    # Avoids tl.dot so the reduction runs in true fp32 (no fp16 Cube MMA),
    # which is required to match the fp32 reference within tolerance.
    q = tl.load(base + offs_i[:, None] * N + offs_j[None, :])
    k = tl.load(base + offs_j[:, None] * N + offs_i[None, :])  # k = x^T
    v = tl.load(base + offs_i[:, None] * N + offs_j[None, :])  # v = x

    scores = tl.sum(q * k, axis=1) * scale  # [N]

    m = tl.max(scores, axis=0)
    p = tl.exp(scores - m)
    denom = tl.sum(p, axis=0)
    w = p / denom  # [N] attention weights, rows sum to 1

    out = tl.sum(w[:, None] * v, axis=1)  # [N] = (softmax(x x^T) @ x)[i]

    tl.store(outb + offs_i * N + offs_j, out[:, None])


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, N = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        # F.scaled_dot_product_attention applies the canonical 1/sqrt(head_dim)
        # factor together with the provided scale, so the effective q @ k^T
        # scale is scaling_factor / sqrt(head_dim).
        eff = self.scaling_factor / (self.attention_head_size ** 0.5)
        _sdpa_self_kernel[(B,)](
            x, out, N, eff,
            BLOCK_N=N,
        )
        return out
