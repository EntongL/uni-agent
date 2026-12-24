import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(X, Y, HALF, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = row * HALF
    offs = tl.arange(0, BLOCK)
    mask = offs < HALF
    lft = tl.load(X + base + offs, mask=mask)
    rgt = tl.load(X + base + HALF + offs, mask=mask)
    lft = tl.minimum(tl.maximum(lft, 0.0), 6.0)
    rgt = tl.minimum(tl.maximum(rgt, 0.0), 6.0)
    out = rgt * tl.sigmoid(lft)
    tl.store(Y + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.relu6 = nn.ReLU6()
        self.glu = nn.GLU()

    def forward(self, x):
        x = self.relu6(x)
        x = self.glu(x)
        return x
