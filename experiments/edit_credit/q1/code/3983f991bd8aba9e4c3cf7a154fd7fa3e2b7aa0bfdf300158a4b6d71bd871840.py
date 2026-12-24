import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_softplus_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # ReLU6: clamp to [0, 6]
    x = tl.maximum(x, 0.0)
    x = tl.minimum(x, 6.0)
    # softplus: log(1 + exp(x))
    y = tl.log(1.0 + tl.exp(x))
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _relu6_softplus_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y.view(orig_shape)
