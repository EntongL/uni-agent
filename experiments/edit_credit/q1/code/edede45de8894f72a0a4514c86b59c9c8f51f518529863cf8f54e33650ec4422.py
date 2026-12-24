import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(X, Out, half_width: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, half_width)
    a = tl.load(X + row * half_width * 2 + cols)
    b = tl.load(X + row * half_width * 2 + half_width + cols)
    silu_a = a * tl.sigmoid(a)
    silu_b = b * tl.sigmoid(b)
    result = silu_a * tl.sigmoid(silu_b)
    tl.store(Out + row * half_width + cols, result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows, width = x.shape
        half_width = width // 2
        out = torch.empty(rows, half_width, dtype=x.dtype, device=x.device)
        _silu_glu_kernel[(rows,)](x, out, half_width)
        return out
