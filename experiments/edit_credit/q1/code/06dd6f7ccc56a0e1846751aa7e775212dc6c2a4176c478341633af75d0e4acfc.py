import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_sign_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    sig = tl.sigmoid(x)
    val = tl.where(sig > 0.5, 1.0, -1.0)
    val = val.to(Out.dtype.element_ty)
    tl.store(Out + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        x = x.contiguous()
        out = out.contiguous()
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sigmoid_sign_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
