import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu2_kernel(X, W1, W2, OUT, n_elements, n_channels, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    flat = tl.load(X + offs, mask=mask)
    # channel index into the weight vectors (PReLU weights are applied along dim=1)
    c = (offs // n_channels) % n_channels
    w1 = tl.load(W1 + c, mask=mask)
    w2 = tl.load(W2 + c, mask=mask)
    # Reproduce the two sequential PReLU ops with the reference's own branch
    # structure (x > 0 ? x : w * x) rather than a max/min decomposition.
    m1 = flat > 0.0
    x1 = tl.where(m1, flat, w1 * flat)          # prelu1(x)
    m2 = x1 > 0.0
    out = tl.where(m2, x1, w2 * x1)             # prelu2(prelu1(x))
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = num_parameters
        # Mirror the reference: two PReLU modules with the same learnable weights.
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        w1 = self.prelu1.weight
        w2 = self.prelu2.weight
        n_channels = x.size(1)
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _prelu2_kernel[grid](x, w1, w2, out, n_elements, n_channels, BLOCK_SIZE=BLOCK_SIZE)
        return out
