import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(X, OUT, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, N, BLOCK):
        idx = start + offs
        mask = idx < N
        x = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        ax = tl.abs(x)
        loss = tl.where(ax <= 1.0, 0.5 * x * x, ax - 0.5)
        acc += loss
    total = tl.sum(acc)
    tl.store(OUT, total / N)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((), device=x.device, dtype=torch.float32)
        n = x.numel()
        _smooth_l1_kernel[(1,)](x, out, n, BLOCK=256)
        return out
