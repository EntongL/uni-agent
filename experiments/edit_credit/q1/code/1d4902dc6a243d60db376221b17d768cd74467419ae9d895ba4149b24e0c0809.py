import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_relu_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    start = pid * BLOCK
    step = num_progs * BLOCK
    for base in range(start, N, step):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        x = tl.minimum(tl.maximum(x, -1.0), 1.0)
        x = tl.maximum(x, 0.0)
        tl.store(Out + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (256,)
        _hardtanh_relu_kernel[grid](x, out, n, BLOCK=1024)
        return out
