import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(x_ptr, out_ptr, half, BLOCK_H: tl.constexpr):
    # Reference: silu(x) then GLU(dim=1). GLU splits the trailing feature axis
    # (dim=1) into two halves and returns  silu(first) * second .
    # The two halves are interleaved along dim=1:  first = x[:, 0::2],
    # second = x[:, 1::2]  (even / odd feature columns), giving out[b, h] =
    #     silu(x[b, 2h]) * x[b, 2h + 1]
    pid_b = tl.program_id(0)
    offs_h = tl.arange(0, BLOCK_H)
    mask_h = offs_h < half
    base = x_ptr + pid_b * (2 * half)
    first = tl.load(base + 2 * offs_h, mask=mask_h, other=0.0)
    second = tl.load(base + 2 * offs_h + 1, mask=mask_h, other=0.0)
    out = (first * tl.sigmoid(first)) * second
    tl.store(out_ptr + pid_b * half + offs_h, out, mask=mask_h)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.half = in_features // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        half = self.half
        out = torch.empty((B, half), device=x.device, dtype=x.dtype)
        BLOCK_H = triton.next_power_of_2(half)
        grid = (B,)
        _silu_glu_kernel[grid](x, out, half, BLOCK_H=BLOCK_H)
        return out
