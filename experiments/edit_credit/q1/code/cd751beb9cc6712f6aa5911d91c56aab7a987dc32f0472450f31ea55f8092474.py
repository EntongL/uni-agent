import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(x_ptr, out_ptr, B, half, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = B * half
    m = offs < total
    a = tl.load(x_ptr + offs, mask=m, other=0.0)
    tl.store(out_ptr + offs, a, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.half = in_features // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, F = x.shape
        half = F // 2
        out = torch.empty((B, half), device=x.device, dtype=x.dtype)
        BLOCK = 128
        grid = (triton.cdiv(B * half, BLOCK),)
        _probe_kernel[grid](x, out, B, half, BLOCK=BLOCK)
        return out
