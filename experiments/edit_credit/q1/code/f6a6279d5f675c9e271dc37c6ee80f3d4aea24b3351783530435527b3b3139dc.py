import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_self_kernel(X, OUT,
                      scale,
                      H,
                      BLOCK_H: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    xbase = X + b * H * H
    rbase = xbase + h * H          # row vector x[b,h,:]
    r0base = xbase                 # row vector x[b,0,:]

    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    # logits[h,j] = scale * dot(r[h,:], r[j,:])  for j = 0..H-1
    # row j of X[b] is x[b,j,:]
    j = offs[:, None]              # (BLOCK_H,1)
    d = offs[None, :]              # (1,BLOCK_H)
    rj = tl.load(xbase + j * H + d, mask=(j < H) & (d < H), other=0.0)  # (BLOCK_H,BLOCK_H) = x[b,j,d]
    rh = tl.load(rbase + offs, mask=mask, other=0.0)                    # (BLOCK_H,)
    logits = tl.sum(rj * rh[None, :], axis=1) * scale                  # (BLOCK_H,)
    logits = tl.where(mask, logits, float('-inf'))

    m = tl.max(logits, 0)
    p = tl.exp(logits - m)
    denom = tl.sum(p, 0)

    # out[h,d] = sum_j p[j] * x[b,j,d] / denom
    xT = tl.load(xbase + d * H + j, mask=(j < H) & (d < H), other=0.0)  # (BLOCK_H,BLOCK_H) = x[b,d,j]
    out = tl.sum(p[:, None] * xT, axis=0) / denom                      # (BLOCK_H,) = out[h,d]
    tl.store(OUT + b * H * H + h * H + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        H = self.attention_head_size
        out = torch.empty_like(x)
        BLOCK_H = triton.next_power_of_2(H)
        _sdpa_self_kernel[(B, H)](x, out, self.scaling_factor, H, BLOCK_H=BLOCK_H)
        return out
