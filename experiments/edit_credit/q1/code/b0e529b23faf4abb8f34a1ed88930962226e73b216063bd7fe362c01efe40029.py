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
    # scores = (q @ k^T) * scale,  out = softmax(scores) @ v.
    q = tl.load(base + offs_i[:, None] * N + offs_j[None, :])
    k = tl.load(base + offs_j[:, None] * N + offs_i[None, :])  # k = x^T
    v = tl.load(base + offs_i[:, None] * N + offs_j[None, :])  # v = x

    scores = tl.dot(q, k) * scale
    m = tl.max(scores, axis=1)
    p = tl.exp(scores - m[:, None])
    denom = tl.sum(p, axis=1)
    p = p / denom[:, None]
    out = tl.dot(p, v)

    tl.store(outb + offs_i[:, None] * N + offs_j[None, :], out)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, N = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        # The reference passes scale=scaling_factor to
        # F.scaled_dot_product_attention; this kernel applies that scale to the
        # q @ k^T scores.
        _sdpa_self_kernel[(B,)](
            x, out, N, self.scaling_factor,
            BLOCK_N=N,
        )
        return out
