import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(x_ptr, out_ptr, half, BLOCK_H: tl.constexpr):
    # Reference: silu(x) then GLU(dim=1). GLU splits the trailing feature axis
    # (dim=1) into the first half (x1) and second half (x2) and returns
    #     silu(x1) * x2
    # so out[b, h] = silu(x[b, h]) * x[b, h + half].
    pid_b = tl.program_id(0)
    offs_h = tl.arange(0, BLOCK_H)
    mask_h = offs_h < half
    base = x_ptr + pid_b * (2 * half)
    a = tl.load(base + offs_h, mask=mask_h, other=0.0)
    b = tl.load(base + half + offs_h, mask=mask_h, other=0.0)
    out = (a * tl.sigmoid(a)) * b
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
