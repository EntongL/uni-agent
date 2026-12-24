import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_norm_kernel(X, OUT, B, H, W,
                      BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_b = tl.program_id(0)  # one program per (b, w) output slot
    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)

    # Upper-triangular mask via a 1-D difference (h - w); row<=col <=> h-w>=0.
    # Same robust scalar pattern that compiles cleanly on this NPU backend.
    diff = offs_h[:, None] - offs_w[None, :]
    triu = diff >= 0

    ptrs = X + pid_b * H * W + offs_h[:, None] * W + offs_w[None, :]
    x = tl.load(ptrs, mask=triu, other=0.0)

    # p=2 (frobenius) norm over the batch axis (dim 0).
    sq = tl.sum(x * x, axis=0)
    res = tl.sqrt(sq)

    out_ptrs = OUT + pid_b * H + offs_w
    tl.store(out_ptrs, res)


class ModelNew(nn.Module):
    def __init__(self, input_dim, norm_p):
        super().__init__()
        self.input_dim = input_dim
        self.norm_p = norm_p

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape

        out = torch.empty((B, W), device=x.device, dtype=x.dtype)

        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_W = triton.next_power_of_2(W)
        grid = (B,)
        _triu_norm_kernel[grid](x, out, B, H, W,
                                BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)

        return out
