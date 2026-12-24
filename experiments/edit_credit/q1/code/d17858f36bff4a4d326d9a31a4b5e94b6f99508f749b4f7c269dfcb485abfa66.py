import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_3d_kernel(X, OUT, F2, M, K, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row = offs // F2
    col = offs % F2
    a = tl.load(X + row * (2 * F2) + col).to(tl.float32)
    b = tl.load(X + row * (2 * F2) + F2 + col).to(tl.float32)
    sig = tl.sigmoid(a)
    res = (a * sig) * b
    tl.store(OUT + row * K + col, res.to(X.dtype.element_ty))


@triton.jit
def _silu_glu_2d_kernel(X, OUT, HALF, ROWSTRIDE, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row = offs // HALF
    col = offs % HALF
    a = tl.load(X + row * ROWSTRIDE + col).to(tl.float32)
    b = tl.load(X + row * ROWSTRIDE + HALF + col).to(tl.float32)
    sig = tl.sigmoid(a)
    res = (a * sig) * b
    tl.store(OUT + row * HALF + col, res.to(X.dtype.element_ty))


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
            # nn.GLU(dim=1): split the feature dimension (dim=1) in half.
            M = x.shape[0]
            F = x.shape[1]
            K = x.shape[2]
            F2 = F // 2
            out = torch.empty((M, 1, K), device=x.device, dtype=x.dtype)
            flat = x.view(-1, 2 * F2)
            oflat = out.view(-1, K)
            total = M * F2
            grid = (triton.cdiv(total, BLOCK_SIZE),)
            _silu_glu_3d_kernel[grid](flat, oflat, F2, M, K, BLOCK_SIZE=BLOCK_SIZE)
            return out
        # Fallback: 2D tensor, split the last dimension in half.
        half = self.half
        batch = x.shape[0]
        rowstride = x.stride(-1)
        out = torch.empty((batch, half), device=x.device, dtype=x.dtype)
        total = batch * half
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _silu_glu_2d_kernel[grid](x, out, half, rowstride, BLOCK_SIZE=BLOCK_SIZE)
        return out
