import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_half_hardsigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    start = tl.program_id(0) * BLOCK_SIZE
    for base in tl.range(start, N, BLOCK_SIZE * tl.num_programs(0)):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        # Mish(x) = x * sigmoid(x)
        m = x * tl.sigmoid(x)
        # half = Mish(x) / 2.0
        h = m * 0.5
        # F.hardsigmoid(h) = clamp(0.2 * h + 0.5, 0, 1)
        y = h * 0.2 + 0.5
        y = tl.minimum(tl.maximum(y, 0.0), 1.0)
        tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _mish_half_hardsigmoid_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
