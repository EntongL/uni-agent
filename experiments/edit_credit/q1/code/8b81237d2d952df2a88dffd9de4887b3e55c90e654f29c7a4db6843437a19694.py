import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(X, OUT, HALF, ROWSTRIDE, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row = offs // HALF
    col = offs % HALF
    a = tl.load(X + row * ROWSTRIDE + col)
    b = tl.load(X + row * ROWSTRIDE + HALF + col)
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
        half = self.half
        rowstride = x.stride(-1)
        flat = x.reshape(-1, rowstride)
        rows = flat.shape[0]
        out = torch.empty_like(x)
        total = rows * half
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _silu_glu_kernel[grid](flat, out.view(-1, rowstride), half, rowstride,
                               BLOCK_SIZE=BLOCK_SIZE)
        return out
