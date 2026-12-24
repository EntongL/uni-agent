import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_elem_kernel(X, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask).to(tl.float32)
    # torch F.mish fp32 math: sigmoid(x) in fp32, then product in fp32, cast to out dtype.
    y = x * tl.sigmoid(x)
    tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, L = x.shape
        N = B * L
        out = torch.empty((B, L), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _mish_elem_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
