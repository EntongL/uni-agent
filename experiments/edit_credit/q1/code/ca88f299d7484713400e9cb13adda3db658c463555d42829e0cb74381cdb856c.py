import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_loop(X, Out,
               B, D,
               SCALE,
               BLOCK_D: tl.constexpr):
    b = tl.program_id(0)
    d = tl.program_id(1)

    db = tl.arange(0, BLOCK_D)
    q = tl.load(X + b * D + db)

    # Collect scores s[b2] = dot(q, X[b2]) * scale into a [B] vector.
    offs = tl.arange(0, B)
    ptrs = X + offs[:, None] * D + db[None, :]
    kmat = tl.load(ptrs)                       # [B, BD]
    s = tl.sum(q[None, :] * kmat, 1) * SCALE   # [B]

    # Online softmax (vector ops only; no scalar tl.maximum / tl.exp).
    m = tl.max(s, 0)
    e = tl.exp(s - m)
    z = tl.sum(e, 0)
    w = e / z                                  # [B]

    # out[b,d] = sum_b2 w[b2] * X[b2,d]
    vcol = tl.load(X + offs * D + d)           # [B]
    o = tl.sum(w * vcol, 0)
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
        _sdpa_loop[(B, D)](x, out, B, D, self.scaling_factor,
                           BLOCK_D=BLOCK_D)
        return out
