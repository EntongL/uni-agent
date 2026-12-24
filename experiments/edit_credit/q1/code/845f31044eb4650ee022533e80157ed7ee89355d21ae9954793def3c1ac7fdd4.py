import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _score_kernel(Q, K, S,
                  B, D,
                  SCALE,
                  BLOCK_D: tl.constexpr):
    b = tl.program_id(0)
    b2 = tl.program_id(1)
    d = tl.arange(0, BLOCK_D)
    qb = tl.load(Q + b * D + d)
    kb = tl.load(K + b2 * D + d)
    s = tl.sum(qb * kb) * SCALE
    tl.store(S + b * B + b2, s)


@triton.jit
def _out_kernel(S, V, Out,
                B, D,
                BLOCK_D: tl.constexpr):
    b = tl.program_id(0)
    d = tl.program_id(1)

    offs = tl.arange(0, BLOCK_D)
    mask = offs < B
    s = tl.load(S + b * B + offs, mask=mask, other=float('-inf'))

    m = tl.max(s, 0)
    e = tl.exp(s - m)
    e = tl.where(mask, e, 0.0)
    z = tl.sum(e, 0)
    w = e / z

    vb = tl.load(V + offs * D + d, mask=mask, other=0.0)
    o = tl.sum(w * vb, 0)
    tl.store(Out + b * D + d, o)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, D = x.shape
        dev = x.device
        out = torch.empty_like(x)
        S = torch.empty((B, B), device=dev, dtype=x.dtype)
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_B = triton.next_power_of_2(B)
        _score_kernel[(B, B)](x, x, S, B, D, self.scaling_factor,
                              BLOCK_D=BLOCK_D)
        _out_kernel[(B, D)](S, x, out, B, D, BLOCK_D=BLOCK_B)
        return out
