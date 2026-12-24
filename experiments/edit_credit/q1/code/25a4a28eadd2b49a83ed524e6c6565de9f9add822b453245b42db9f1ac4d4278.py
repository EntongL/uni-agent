import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(X + offs, mask=mask).to(tl.float32)
    sig = tl.sigmoid(a)
    res = a * sig
    tl.store(OUT + offs, res.to(X.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        out = torch.empty((n,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _silu_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
