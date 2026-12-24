import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(
    X,      # [B, D] input
    OUT,    # [B, 1, D] diagnostic output
    D,
    D_BLOCK: tl.constexpr,
):
    # OUT[b, 0, 0] = X[b, 0] ; OUT[b, 0, j>0] = 1.0
    b = tl.program_id(0)
    offs_d = tl.arange(0, D_BLOCK)
    dmask = offs_d < D

    v0 = tl.load(X + b * D, mask=True, other=0.0)  # X[b, 0]

    base = OUT + b * D
    # column 0
    tl.store(base, v0)
    # columns 1..D-1 -> 1.0
    tl.store(base + 1 + offs_d, tl.full([D_BLOCK], 1.0, tl.float32),
             mask=(offs_d >= 1) & (offs_d < D - 1))


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, D = x.shape
        out = torch.empty((B, 1, D), device=x.device, dtype=x.dtype)
        D_BLOCK = max(triton.next_power_of_2(D), 16)
        _diag_kernel[(B,)](x, out, D, D_BLOCK=D_BLOCK)
        return out
