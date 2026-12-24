import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_vec(X, Out,
              B, D,
              SCALE,
              BLOCK_D: tl.constexpr,
              BLOCK_B: tl.constexpr):
    b = tl.program_id(0)
    db = tl.arange(0, BLOCK_D)
    db = tl.where(db < D, db, 0)

    qb = tl.load(X + b * D + db)  # [BD]
    qb = tl.where(db < D, qb, 0.0)
    kb = tl.load(X + tl.arange(0, BLOCK_B)[:, None] * D + db[None, :])  # [BB,BD]

    s = tl.dot(qb, tl.trans(kb)) * SCALE  # [BB]
    bb = tl.arange(0, BLOCK_B)
    s = tl.where(bb < B, s, float('-inf'))

    m = tl.max(s, 0)
    e = tl.exp(s - m)
    e = tl.where(bb < B, e, 0.0)
    z = tl.sum(e, 0)
    w = e / z  # [BB]

    vb = tl.load(X + bb[:, None] * D + db[None, :], mask=(bb[:, None] < B), other=0.0)  # [BB,BD]
    ob = tl.dot(w, vb)  # [BD]

    ob = tl.where(db < D, ob, 0.0)
    tl.store(Out + b * D + db, ob, mask=db < D)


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
        BLOCK_B = triton.next_power_of_2(B)
        _sdpa_vec[(B,)](x, out, B, D, self.scaling_factor,
                        BLOCK_D=BLOCK_D, BLOCK_B=BLOCK_B)
        return out
