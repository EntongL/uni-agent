import torch
import torch.nn as nn
import triton
import triton.language as tl


# Scaled dot-product attention with Q = K = V = x (x: [B, D]).
#   x: [B, D] -> unsqueeze(1) -> [B,1,D,D]; squeeze(1) -> [B,D,D].
# For each query i: out[i] = softmax_j( scale * <x_i, x_j> ) . x_j
# Flash-style Triton SDPA: one program per query row, looping over key/value tiles.
@triton.jit
def _sdpa_kernel(X, OUT, scale,
                 D: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    i = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    base = X + b * D * D

    q = tl.load(base + i * D + offs, mask=m, other=0.0)          # [BLOCK]
    m_i = tl.full([BLOCK], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK], tl.float32)
    acc = tl.zeros([BLOCK], tl.float32)

    for j in tl.range(0, D, BLOCK):
        offs_j = j + tl.arange(0, BLOCK)
        mj = offs_j < D
        # scores[j'] = scale * dot(q, k[j'])   (elementwise sum, fp32)
        k = tl.load(base + offs_j[:, None] * D + offs[None, :], mask=mj[:, None], other=0.0)
        scores = scale * tl.sum(k * q[None, :], 1)
        scores = tl.where(mj, scores, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, 0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        l_i = l_i * alpha + tl.sum(p, 0)
        v = tl.load(base + offs_j[:, None] * D + offs[None, :], mask=mj[:, None], other=0.0)
        acc = acc * alpha + tl.sum(p[:, None] * v, 0)
        m_i = m_new

    acc = acc / l_i
    tl.store(OUT + (b * D + i) * D + offs, acc, mask=m)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, D = x.shape
        out = torch.empty((B, D, D), device=x.device, dtype=x.dtype)
        BLOCK = max(16, triton.next_power_of_2(D))
        _sdpa_kernel[(B, D)](x, out, float(self.scaling_factor), D, BLOCK)
        return out
