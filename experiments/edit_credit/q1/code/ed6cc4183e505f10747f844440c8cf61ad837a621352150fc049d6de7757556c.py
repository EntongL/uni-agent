import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu2_kernel(X, W1, W2, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    c = (offs // N) % N
    w1 = tl.load(W1 + c, mask=mask)
    w2 = tl.load(W2 + c, mask=mask)

    x = tl.load(X + offs, mask=mask)
    t = tl.where(x > 0, x, w1 * x)
    y = tl.where(t > 0, t, w2 * t)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        w1 = self.prelu1.weight
        w2 = self.prelu2.weight

        N = x.numel()
        out = torch.empty_like(x)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)

        _prelu2_kernel[grid](x, w1, w2, out, N, BLOCK_SIZE)

        return out
