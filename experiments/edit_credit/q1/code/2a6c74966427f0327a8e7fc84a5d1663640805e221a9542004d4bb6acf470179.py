import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tanh_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(X + offsets, mask=mask)
    x = tl.maximum(x, 0.0)          # relu
    # tanh via exp: tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
    e2x = tl.exp(2.0 * x)
    y = (e2x - 1.0) / (e2x + 1.0)
    tl.store(OUT + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _relu_tanh_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)
