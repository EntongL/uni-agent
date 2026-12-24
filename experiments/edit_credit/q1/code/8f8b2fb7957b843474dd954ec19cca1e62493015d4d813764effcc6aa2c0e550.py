import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(X, W, Out,
                  N, C, M,
                  BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    c = (offs // M) % C
    w = tl.load(W + c, mask=mask)
    x = tl.load(X + offs, mask=mask)
    out = tl.where(x > 0, x, x * w)
    tl.store(Out + offs, out, mask=mask)


def _prelu(x, weight):
    # x: (N, C, M) contiguous; weight: (C,)
    N, C, M = x.shape
    out = torch.empty_like(x)
    total = x.numel()
    BLOCK_SIZE = 128
    grid = (triton.cdiv(total, BLOCK_SIZE),)
    _prelu_kernel[grid](x, weight, out, N, C, M, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        x = _prelu(x, self.prelu1.weight)
        x = _prelu(x, self.prelu2.weight)
        return x
