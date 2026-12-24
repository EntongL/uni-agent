import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(x_ptr, out_ptr, B, F, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < (F // 2)
    offs = row * F + cols
    x1 = tl.load(x_ptr + offs, mask=mask)
    x2 = tl.load(x_ptr + offs + (F // 2), mask=mask)
    a = x1 * tl.sigmoid(x1)
    b = x2 * tl.sigmoid(x2)
    out = tl.sigmoid(b) * a
    tl.store(out_ptr + row * (F // 2) + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, F = x.shape
        out = torch.empty((B, F // 2), device=x.device, dtype=x.dtype)
        HALF = F // 2
        BLOCK_SIZE = triton.next_power_of_2(HALF)
        _silu_glu_kernel[(B,)](x, out, B, F, BLOCK_SIZE=BLOCK_SIZE)
        return out
