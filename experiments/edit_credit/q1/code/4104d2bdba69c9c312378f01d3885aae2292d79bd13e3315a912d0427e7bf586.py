import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(x_ptr, out_ptr, in_features, BLOCK: tl.constexpr):
    half = in_features // 2
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < half
    a = tl.load(x_ptr + pid * in_features + offs, mask=mask, other=0.0)
    b = tl.load(x_ptr + pid * in_features + half + offs, mask=mask, other=0.0)
    silu_a = a * tl.sigmoid(a)
    silu_b = b * tl.sigmoid(b)
    result = silu_a * silu_b
    tl.store(out_ptr + pid * half + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch = x.shape[0]
        half = self.in_features // 2
        out = torch.empty((batch, half), device=x.device, dtype=x)
        BLOCK = max(half, 16)
        _silu_glu_kernel[(batch,)](x, out, self.in_features, BLOCK=BLOCK)
        return out
