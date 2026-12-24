import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_partial_kernel(X, Out, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK
    idx = offs
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    while idx < N:
        x = tl.load(X + idx).to(tl.float32)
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
        out = torch.empty(1, device=x.device, dtype=torch.float32)
        grid = (256,)
        _smooth_l1_partial_kernel[grid](x, out, n, BLOCK=256)
        partial = out.view(-1)
        total = partial.sum()
        return total / n
