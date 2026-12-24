import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(X, W, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    w = tl.load(W, mask=mask, other=0.0)
    y = tl.where(x > 0, x, x * w)
    tl.store(Y + offs, y, mask=mask)


def _apply_prelu(x, w):
    x = x.contiguous()
    out = torch.empty_like(x)
    N = x.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    _prelu_kernel[grid](x, w, out, N, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        x = _apply_prelu(x, self.prelu1.weight)
        x = _apply_prelu(x, self.prelu2.weight)
        return x
