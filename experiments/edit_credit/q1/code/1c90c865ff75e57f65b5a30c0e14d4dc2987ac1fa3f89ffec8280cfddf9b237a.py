import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _double_prelu_kernel(X, W1, W2, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    w1 = tl.load(W1)
    w2 = tl.load(W2)
    y1 = tl.where(x >= 0, x, w1 * x)
    y2 = tl.where(y1 >= 0, y1, w2 * y1)
    tl.store(Y + offs, y2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        x = x.contiguous()
        w1 = self.prelu1.weight
        w2 = self.prelu2.weight

        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        out = torch.empty_like(x)
        _double_prelu_kernel[grid](x, w1, w2, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
