import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_sum_kernel(X, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = 0.0
    for i in range(pid * BLOCK, N, num_progs * BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        total += tl.sum(tl.acos(x))
    tl.atomic_add(OUT, total)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.zeros((), dtype=x.dtype, device=x.device)
        n = x.numel()
        BLOCK = 4096
        grid = (256,)
        _acos_sum_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
