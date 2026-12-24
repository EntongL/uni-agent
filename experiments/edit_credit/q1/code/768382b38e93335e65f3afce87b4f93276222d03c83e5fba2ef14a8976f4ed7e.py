import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(X, Out, N, BLOCK: tl.constexpr):
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, N, BLOCK * tl.num_programs(0)):
        offs = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        absx = tl.abs(x)
        # smooth_l1 (reduction='mean', beta=1):
        #   loss_i = 0.5 * x^2 if |x| < 1 else |x| - 0.5
        loss = tl.where(absx < 1.0, 0.5 * x * x, absx - 0.5)
        acc += loss
    tl.store(Out + tl.arange(0, BLOCK), tl.sum(acc))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _smooth_l1_kernel[(1,)](x, out, n, BLOCK=1024)
        return out
