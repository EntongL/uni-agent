import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(X, OUT, HALF, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row = offs // HALF
    col = offs % HALF
    a = tl.load(X + row * (2 * HALF) + col)
    b = tl.load(X + row * (2 * HALF) + HALF + col)
    a = a.to(tl.float32)
    b = b.to(tl.float32)
    sig = tl.sigmoid(a)
    res = (a * sig) * b
    tl.store(OUT + offs, res.to(X.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.half = in_features // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch = x.shape[0]
        half = self.half
        out = torch.empty((batch, half), device=x.device, dtype=x.dtype)
        total = batch * half
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _silu_glu_kernel[grid](x, out, half, BLOCK_SIZE=BLOCK_SIZE)
        return out
