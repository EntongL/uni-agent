import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_fused(X, Out,
                B, D,
                SCALE,
                BLOCK_D: tl.constexpr):
    b = tl.program_id(0)
    d = tl.program_id(1)

    db = tl.arange(0, BLOCK_D)
    q = tl.load(X + b * D + db)

    m = float('-inf')
    z = 0.0
    acc = 0.0
    for b2 in tl.range(0, B):
        k = tl.load(X + b2 * D + db)
        s = tl.sum(q * k) * SCALE
        m_new = tl.maximum(m, s)
        corr = tl.exp(m - m_new)
        e = tl.exp(s - m_new)
        v = tl.load(X + b2 * D + d)
        acc = acc * corr + e * v
        z = z * corr + e
        m = m_new

    o = acc / z
    tl.store(Out + b * D + d, o)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, D = x.shape
        out = torch.empty_like(x)
        BLOCK_D = triton.next_power_of_2(D)
        _sdpa_fused[(B, D)](x, out, B, D, self.scaling_factor,
                            BLOCK_D=BLOCK_D)
        return out
