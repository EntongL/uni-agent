import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(X, Out, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK
    idx = offs
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    while idx < N:
        mask = idx < N
        x = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        ax = tl.abs(x)
        val = tl.where(ax <= 1.0, 0.5 * x * x, ax - 0.5)
        acc += val
        idx += BLOCK
    tl.store(Out + tl.program_id(0), tl.sum(acc))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        nprog = triton.cdiv(n, 256)
        partial = torch.empty(nprog, device=x.device, dtype=torch.float32)
        _smooth_l1_kernel[(nprog,)](x, partial, n, BLOCK=256)
        total = partial.sum()
        result = total / n
        return [result]
