import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_where_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    sig = tl.sigmoid(x)
    val = tl.where(sig > 0.5, 1.0, -1.0)
    tl.store(Out + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        x = x.contiguous()
        x2 = x.reshape(-1)
        N = x2.numel()
        out = torch.empty_like(x2)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sigmoid_where_kernel[grid](x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
