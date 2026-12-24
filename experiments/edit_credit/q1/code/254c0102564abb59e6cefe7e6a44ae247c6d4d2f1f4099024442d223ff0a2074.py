import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(x_ptr, out_ptr,
                     B, half,
                     BLOCK_H: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < half

    base = x_ptr + pid_b * (2 * half)
    a = tl.load(base + offs_h, mask=mask_h, other=0.0)
    b = tl.load(base + half + offs_h, mask=mask_h, other=0.0)

    silu_a = a * tl.sigmoid(a)
    silu_b = b * tl.sigmoid(b)

    out = silu_a * silu_b

    out_offs = pid_b * half + offs_h
    tl.store(out_ptr + out_offs, out, mask=mask_h)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.half = in_features // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, F = x.shape
        half = F // 2
        out = torch.empty((B, half), device=x.device, dtype=x.dtype)

        BLOCK_H = triton.next_power_of_2(half)
        grid = (B, triton.cdiv(half, BLOCK_H))
        _silu_glu_kernel[grid](x, out, B, half, BLOCK_H=BLOCK_H)
        return out
