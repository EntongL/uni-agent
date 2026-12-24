import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_relu_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x32 = x.to(tl.float32)
    isinf = (x32 == float("inf")) | (x32 == float("-inf"))
    out = tl.where(isinf, 1.0, 0.0)
    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isinf_relu_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
