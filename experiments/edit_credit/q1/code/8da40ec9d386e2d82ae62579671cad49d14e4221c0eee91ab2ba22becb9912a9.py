import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(X, OUT, F2, M, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row = offs // F2
    col = offs % F2
    a = tl.load(X + row * (2 * F2) + col).to(tl.float32)
    b = tl.load(X + row * (2 * F2) + F2 + col).to(tl.float32)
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
        ndim = x.dim()
        BLOCK_SIZE = 256
        if ndim >= 3:
            M = x.shape[0]
            F = x.shape[1]
            F2 = F // 2
            flat = x.view(M, 2 * F2)
            out = torch.empty((M * F2,), device=x.device, dtype=x.dtype)
            total = M * F2
            grid = (triton.cdiv(total, BLOCK_SIZE),)
            _silu_glu_kernel[grid](flat, out, F2, M, BLOCK_SIZE=BLOCK_SIZE)
            return out
        half = self.half
        batch = x.shape[0]
        rowstride = x.stride(-1)
        flat = x.view(-1, rowstride)
        out = torch.empty((batch * half,), device=x.device, dtype=x.dtype)
        total = batch * half
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _silu_glu_kernel[grid](flat, out, half, batch, BLOCK_SIZE=BLOCK_SIZE)
        return out
