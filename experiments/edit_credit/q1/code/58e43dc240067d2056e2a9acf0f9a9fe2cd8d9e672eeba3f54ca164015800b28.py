import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_self_attn_kernel(X, OUT,
                           B, H,
                           scale,
                           BLOCK_N: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_b = tl.program_id(1)

    offs = tl.arange(0, BLOCK_N)
    in_n = offs < H

    # Whole self-row x[r, :].
    x = tl.load(X + (pid_b * H + pid_r) * H + offs, mask=in_n, other=0.0)

    # Scores to every key n: S_n = scale * dot(x, x[n, :]).
    s = tl.sum(x[:, None] * x[None, :], axis=0) * scale
    s = tl.where(in_n, s, float('-inf'))

    # Softmax over keys.
    m = tl.max(s)
    p = tl.exp(s - m)
    p = tl.where(in_n, p, 0.0)
    l = tl.sum(p)

    # Output row = sum_n p_n * x[n, :].
    out = tl.sum(p[:, None] * x[None, :], axis=0) / l

    tl.store(OUT + (pid_b * H + pid_r) * H + offs, out, mask=in_n)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, H = x.shape
        out = torch.empty_like(x)
        BLOCK_N = 128
        grid = (H, B)
        _sdpa_self_attn_kernel[grid](
            x, out, B, H, self.scaling_factor,
            BLOCK_N=BLOCK_N,
        )
        return out
