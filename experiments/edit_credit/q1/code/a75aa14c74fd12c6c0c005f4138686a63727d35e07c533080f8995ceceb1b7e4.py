import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_sigmoid_kernel(X, W, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    w = tl.load(W, mask=mask)
    pos = tl.maximum(x, 0.0)
    neg = tl.minimum(x, 0.0)
    prelu = pos + w * neg
    y = tl.sigmoid(prelu)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters=1):
        super().__init__()
        self.num_parameters = num_parameters
        self.prelu = nn.PReLU(num_parameters=num_parameters)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        weight = self.prelu.weight
        x2d = x.reshape(-1, x.shape[-1])
        out = torch.empty_like(x)
        out2d = out.reshape(-1, x.shape[-1])
        N = x2d.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _prelu_sigmoid_kernel[grid](x2d, weight, out2d, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
