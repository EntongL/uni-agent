import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_sigmoid_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK, N, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        x = tl.maximum(x, 0.0)
        x = 1.0 / (1.0 + tl.exp(-x))
        tl.store(Out + idx, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 1024
        grid = (256,)
        _relu_sigmoid_kernel[grid](x, out, N, BLOCK=BLOCK, num_warps=4)
        return out
