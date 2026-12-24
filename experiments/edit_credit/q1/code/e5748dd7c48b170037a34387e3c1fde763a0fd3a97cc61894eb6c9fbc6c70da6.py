import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_sign_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # relu then sign: x>0 -> 1, else 0
    res = (x > 0).to(tl.float32)
    tl.store(Y + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x, memory_format=torch.contiguous_format)
        # grid derived directly from element count (no min() wrapper)
        BLOCK_SIZE = 256
        grid = ((triton.cdiv(N, BLOCK_SIZE),),)
        _relu_sign_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y


def get_inputs():
    return [torch.randn(1, 10)]


def get_init_inputs():
    return []
