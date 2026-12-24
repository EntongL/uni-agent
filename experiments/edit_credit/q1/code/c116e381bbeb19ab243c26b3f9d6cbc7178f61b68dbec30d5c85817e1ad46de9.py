import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_masked_kernel(X, OUT, threshold, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    sig = tl.sigmoid(x)
    silu = x * sig
    mask = (x == threshold).to(silu.dtype)
    tl.store(OUT + offs, silu * mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _silu_masked_kernel[grid](x, out, self.threshold, BLOCK_SIZE=BLOCK_SIZE)
        return out
