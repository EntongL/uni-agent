import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(X, OUT, C, H, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    base = row * C + offs
    mask = offs < H

    a = tl.load(X + base, mask=mask, other=0.0)
    b = tl.load(X + base + H, mask=mask, other=0.0)

    silu_a = a / (1.0 + tl.exp(-a))
    out = silu_a * b

    tl.store(OUT + row * H + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.H = in_features // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        C = x.shape[1]
        H = C // 2
        out = torch.empty((x.shape[0], H), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(H)
        _silu_glu_kernel[(x.shape[0],)](x, out, C, H, BLOCK_SIZE=BLOCK_SIZE)
        return out
