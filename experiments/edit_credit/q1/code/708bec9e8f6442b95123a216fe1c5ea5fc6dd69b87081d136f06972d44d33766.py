import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_self_attn(Q, V, Out,
                    B, D,
                    SCALE,
                    BLOCK_D: tl.constexpr):
    b = tl.program_id(0)
    d = tl.program_id(1)

    q = Q + b * D + d
    kbase = V + b * D  # K == V == X
    obase = Out + b * D

    # s = dot(q, k) * scale, k is a single row over D
    k = tl.load(kbase + tl.arange(0, BLOCK_D))
    qvec = tl.load(q + tl.arange(0, BLOCK_D))
    s = tl.sum(qvec * k) * SCALE

    # softmax over a single scalar -> exp(s) / exp(s) = 1
    e = tl.exp(s)
    w = e / e  # == 1.0 (finite, since s is finite)

    # out[b,d] = w * V[b,d]
    v = tl.load(kbase + d)
    tl.store(obase + d, w * v)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, D = x.shape
        out = torch.empty_like(x)
        BLOCK_D = triton.next_power_of_2(max(1, D))
        _sdpa_self_attn[(B, D)](x, x, out, B, D, self.scaling_factor,
                                BLOCK_D=BLOCK_D)
        return out
