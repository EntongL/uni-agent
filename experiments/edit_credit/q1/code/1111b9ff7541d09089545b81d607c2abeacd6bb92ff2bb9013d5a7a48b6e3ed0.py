import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_scores_softmax(x_ptr, P_ptr, B, H, scale, BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    base = x_ptr + b * H
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < H
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    xt = tl.trans(x[:, None])
    s = scale * tl.sum(x[:, None] * xt, 0)
    s = tl.where(mask[None, :], s, float('-inf'))
    m = tl.max(s, 1)
    e = tl.exp(s - m[:, None])
    p = e / tl.sum(e, 1)[:, None]
    tl.store(P_ptr + b * H * H + offs[:, None] * H + offs[None, :], p,
             mask=mask[:, None] & mask[None, :])


@triton.jit
def _sdpa_out(P_ptr, x_ptr, O_ptr, B, H, BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < H
    P = tl.load(P_ptr + b * H * H + offs[:, None] * H + offs[None, :],
                mask=mask[:, None] & mask[None, :], other=0.0).to(tl.float32)
    x = tl.load(x_ptr + b * H + offs, mask=mask, other=0.0).to(tl.float32)
    xt = tl.trans(x[:, None])
    o = tl.sum(P * xt, 1)
    tl.store(O_ptr + b * H + offs, o, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, H = x.shape
        BLOCK_SIZE = triton.next_power_of_2(H)
        P = torch.empty((B, H, H), dtype=torch.float32, device=x.device)
        out = torch.empty_like(x)
        _sdpa_scores_softmax[(B,)](x, P, B, H, self.scaling_factor, BLOCK_SIZE=BLOCK_SIZE)
        _sdpa_out[(B,)](P, x, out, B, H, BLOCK_SIZE=BLOCK_SIZE)
        return out
