import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(X, Out, N, Count, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    acc = 0.0
    for off in range(pid * BLOCK, N, nprog * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        ax = tl.abs(x)
        # smooth_l1 (beta=1): 0.5*x^2 if |x|<1 else |x|-0.5
        loss = tl.where(ax < 1.0, 0.5 * x * x, ax - 0.5)
        acc += tl.sum(loss)
    tl.atomic_add(Out, acc / Count)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        BLOCK = 256
        out = torch.zeros((1,), device=x.device, dtype=x.dtype)
        _smooth_l1_kernel[(256,)](x, out, n, n, BLOCK=BLOCK)
        return out
