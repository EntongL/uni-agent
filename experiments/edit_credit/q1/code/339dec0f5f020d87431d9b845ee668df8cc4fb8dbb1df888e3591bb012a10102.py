import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_self_attn_kernel(X, OUT,
                           B, H,
                           scale,
                           BLOCK_H: tl.constexpr,
                           BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)

    base = (pid_b * H + pid_m) * H
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_H)

    x_ptrs = X + base + offs_k
    x_m = tl.load(x_ptrs)  # [BLOCK_K]

    m = tl.max(x_m) * scale
    e = tl.exp(x_m - m)  # [BLOCK_K]
    denom = tl.sum(e)

    v_ptrs = X + (pid_b * H + offs_n) * H + offs_k
    v = tl.load(v_ptrs)  # [BLOCK_H, BLOCK_K]

    acc = tl.sum(e[None, :] * v, axis=1)  # [BLOCK_H]
    acc = acc / denom

    out_ptrs = OUT + (pid_b * H + offs_n) * H + offs_k
    tl.store(out_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, H = x.shape
        out = torch.empty_like(x)
        BLOCK_H = 128
        BLOCK_K = 128
        grid = (H, B)
        _sdpa_self_attn_kernel[grid](
            x, out, B, H, self.scaling_factor,
            BLOCK_H=BLOCK_H, BLOCK_K=BLOCK_K,
        )
        return out
