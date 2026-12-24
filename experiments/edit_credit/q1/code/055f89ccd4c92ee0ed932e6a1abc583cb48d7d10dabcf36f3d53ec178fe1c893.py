import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_mul_kernel(A, B, OUT, HALF, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row = offs // HALF
    col = offs % HALF
    a = tl.load(A + row * HALF + col)
    b = tl.load(B + row * HALF + col)
    a = a.to(tl.float32)
    b = b.to(tl.float32)
    sig = tl.sigmoid(a)
    res = (a * sig) * b
    tl.store(OUT + offs, res.to(A.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.half = in_features // 2

    def forward(self, x) -> torch.Tensor:
        if isinstance(x, (list, tuple)):
            a = x[0].contiguous()
            b = x[1].contiguous()
            half = self.half
        else:
            x = x.contiguous()
            half = self.half
            a = x[:, :half]
            b = x[:, half:]
        batch = a.shape[0]
        out = torch.empty((batch, half), device=a.device, dtype=a.dtype)
        total = batch * half
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _silu_mul_kernel[grid](a, b, out, half, BLOCK_SIZE=BLOCK_SIZE)
        return out
