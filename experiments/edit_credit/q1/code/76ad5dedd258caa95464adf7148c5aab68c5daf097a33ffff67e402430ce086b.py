import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_sign_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # sigmoid(x) > 0.5  <=>  x > 0 ; values otherwise are -1.0
    y = tl.where(x > 0.0, 1.0, -1.0).to(Y.dtype.element_ty)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sigmoid_sign_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
