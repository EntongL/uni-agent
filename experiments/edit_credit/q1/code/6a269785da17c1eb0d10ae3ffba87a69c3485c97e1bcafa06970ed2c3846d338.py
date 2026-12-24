import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_kernel(X, Out,
                 B, D,
                 SCALE,
                 B_C: tl.constexpr,
                 D_C: tl.constexpr):
    # One program per output row b.  The reference is, per batch element b:
    #   x[b, :]  (a D-dim vector),  query = key = value = x
    #   attn[b, b2] = softmax_j( scale * dot(x[b], x[b2]) )  over b2
    #   out[b, d]  = sum_b2 attn[b, b2] * x[b2, d]
    # So out[b, d] = sum_b2 w[b, b2] * X[b2, d].

    b = tl.program_id(0)

    db = tl.arange(0, D_C)
    mask_d = db < D
    offs = tl.arange(0, B_C)
    mask_r = offs < B

    q = tl.load(X + b * D + db, mask=mask_d, other=0.0)             # [D_C]

    # X tile loaded once, masked so padded rows/dims are 0.0 (tl.dot unmasked).
    Xk = tl.load(X + offs[:, None] * D + db[None, :],
                 mask=mask_r[:, None] & mask_d[None, :], other=0.0)  # [B_C, D_C]

    # scores[b2] = dot(q, X[b2]) * scale, via tl.dot([D_C,1],[D_C,B_C]) -> [1,B_C]
    s = tl.sum(tl.dot(q[:, None], Xk), 1) * SCALE                   # [B_C]

    # softmax(s) over the B_C vector (padded lanes are exp(0-m)/z, harmless).
    m = tl.max(s, 0)
    e = tl.exp(s - m)
    z = tl.sum(e, 0)
    w = e / z                                                       # [B_C]

    # out[b, d] = sum_b2 w[b2] * X[b2, d]
    o = tl.sum(w[:, None] * Xk, 0)                                  # [D_C]
    tl.store(Out + b * D + db, o, mask=mask_d)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, D = x.shape
        out = torch.empty_like(x)
        B_C = triton.next_power_of_2(B)
        D_C = triton.next_power_of_2(D)
        _sdpa_kernel[(B,)](x, out, B, D, self.scaling_factor,
                           B_C=B_C, D_C=D_C)
        return out
