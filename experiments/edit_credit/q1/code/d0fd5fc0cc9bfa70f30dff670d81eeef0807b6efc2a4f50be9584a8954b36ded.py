import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(X, W1, W2, OUT, N, C, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    c = offs % C
    w1 = tl.load(W1 + c, mask=mask)
    w2 = tl.load(W2 + c, mask=mask)
    y1 = tl.where(x > 0, x, w1 * x)
    y2 = tl.where(y1 > 0, y1, w2 * y1)
    tl.store(OUT + offs, y2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = num_parameters
        self.p1 = nn.PReLU(num_parameters)
        self.p2 = nn.PReLU(num_parameters)

    def forward(self, x):
        orig_shape = x.shape
        C = self.num_parameters
        N = x.numel()
        x2 = x.reshape(-1, C)
        out = torch.empty_like(x2)
        w1 = self.p1.weight.reshape(-1)
        w2 = self.p2.weight.reshape(-1)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _prelu_kernel[grid](x2, w1, w2, out, N, C, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
