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
    c = (offs // N) % N
    w = tl.load(W + c, mask=mask)
    y = tl.where(x > 0, x, w * x)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        w1 = self.prelu1.weight
        w2 = self.prelu2.weight

        shape = x.shape
        N = x.numel()

        out = torch.empty_like(x)
        tmp = torch.empty_like(x)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)

        _prelu_kernel[grid](x, w1, tmp, N, BLOCK_SIZE)
        _prelu_kernel[grid](tmp, w2, out, N, BLOCK_SIZE)

        return out
