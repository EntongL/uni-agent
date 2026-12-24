import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(x_ptr, out_ptr, in_features,
                      BLOCK_B: tl.constexpr, BLOCK_F: tl.constexpr):
    b = tl.program_id(0)
    half = in_features // 2
    # first half indices [0, half)
    offs_f = tl.arange(0, BLOCK_F)
    mask_f = offs_f < half
    a = tl.load(x_ptr + b * in_features + offs_f, mask=mask_f, other=0.0)
    b_ = tl.load(x_ptr + b * in_features + half + offs_f, mask=mask_f, other=0.0)
    silu_a = a * tl.sigmoid(a)
    result = silu_a * b_
    tl.store(out_ptr + b * half + offs_f, result, mask=mask_f)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch_size = x.shape[0]
        half = self.in_features // 2
        out = torch.empty((batch_size, half), device=x.device, dtype=x.dtype)
        BLOCK_B = 16
        BLOCK_F = 64
        grid = (batch_size,)
        _silu_glu_kernel[grid](x, out, self.in_features,
                               BLOCK_B=BLOCK_B, BLOCK_F=BLOCK_F)
        return out
