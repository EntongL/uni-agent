import torch
import torch.nn as nn
import triton
import triton.language as tl


# Scaled dot-product attention with Q = K = V = x (x: [B, D]).
#   x: [B, D] -> unsqueeze(1) -> [B,1,D,D]; squeeze(1) -> [B,D,D].
# For each query i: out[i] = softmax_j( scale * <x_i, x_j> ) . x_j
# Canonical Triton SDPA (tl.dot + masked softmax).  Loads Q=K=V as [D,D] tiles;
# scores = dot(Q, K^T); P = softmax(scores); out[b, i, :] = row i of dot(P, V).
@triton.jit
def _sdpa_kernel(X, OUT, scale,
                 D: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    i = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    mm = m[:, None] & m[None, :]

    base = X + b * D * D
    Q = tl.load(base + offs[:, None] * D + offs[None, :], mask=mm, other=0.0)
    K = tl.load(base + offs[:, None] * D + offs[None, :], mask=mm, other=0.0)
    V = K

    scores = tl.dot(Q, tl.trans(K), out_dtype=tl.float32) * scale
    scores = tl.where(mm, scores, float("-inf"))

    m_i = tl.max(scores, 1)
    p = tl.exp(scores - m_i[:, None])
    l_i = tl.sum(p, 1)
    p = p / l_i[:, None]

    o = tl.dot(p, V, out_dtype=tl.float32)
    tl.store(OUT + (b * D + i) * D + offs, o[i, :], mask=m)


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
