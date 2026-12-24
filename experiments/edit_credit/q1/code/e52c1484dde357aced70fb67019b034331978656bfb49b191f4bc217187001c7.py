import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(X, W1, W2, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    w1 = tl.load(W1)
    w2 = tl.load(W2)
    # PReLU: y = max(0, x) + w * min(0, x)
    y1 = tl.maximum(0.0, x) + w1 * tl.minimum(0.0, x)
    y2 = tl.maximum(0.0, y1) + w2 * tl.minimum(0.0, y1)
    tl.store(OUT + offs, y2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        w1 = self.prelu1.weight
        w2 = self.prelu2.weight
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _prelu_kernel[grid](x, w1, w2, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
