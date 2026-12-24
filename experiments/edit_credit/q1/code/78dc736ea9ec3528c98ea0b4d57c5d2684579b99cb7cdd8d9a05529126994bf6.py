import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _copy3d_kernel(
    X,    # [B, D]
    OUT,  # [B, 1, D]
    D,
    D_BLOCK: tl.constexpr,
):
    # OUT[b, 0, d] = X[b, d]   (head axis size 1 shares batch stride D)
    b = tl.program_id(0)
    offs_d = tl.arange(0, D_BLOCK)
    dmask = offs_d < D
    row = tl.load(X + b * D + offs_d, mask=dmask, other=0.0)
    tl.store(OUT + b * D + offs_d, row, mask=dmask)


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
        _copy3d_kernel[(B,)](x, out, D, D_BLOCK=D_BLOCK)
        return out
